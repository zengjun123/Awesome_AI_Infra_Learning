#include "../reduce.cuh"
#include <stdexcept>

constexpr int MAX_BLCOK_THREADS = 512;          // 单个 block 的线程上限
constexpr int TILE_THEADS = 256;                // 单个 block 的实际线程
constexpr int TILE_ITEMS = 16;                  // 单个线程负责的元素个数
constexpr int TILE_SIZE = TILE_THEADS * TILE_ITEMS;     // 单个 Tile 实际处理的元素

struct TileStats{
    float maximum;
    float exp_sum;
};

struct TileSpace{
    TileStats* data = nullptr;

    TileSpace() {
        constexpr int MAX_TILES = CEIL(500000, TILE_SIZE);
        static_assert(MAX_TILES <= TILE_THEADS, "One thread is needed per tile");
        
        const auto err = cudaMalloc(&data, MAX_TILES * sizeof(TileStats));
        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    }


    ~TileSpace() {
        cudaFree(data);
    }
};



template <int Items>
__global__ __launch_bounds__(MAX_BLCOK_THREADS)
void block_softmax(const float* input, float* output, int N, TileStats* tile_stats=nullptr) {
    const int first = blockIdx.x * (blockDim.x * Items) + threadIdx.x;
    float values[Items];            // 寄存器？实际Shared Memory?
    
    
    // 1. 计算最大值
    float maximum = -CUDART_INF_F;

    #pragma unroll
    for (int k = 0; k < Items; k++) {
        const int i = first + blockDim.x * k;
        values[k] = i < N ? input[i] : -CUDART_INF_F;
        maximum = fmax(maximum, values[k]);
    }
    maximum = block_max(maximum);

    // 2. 计算指数和
    float exp_sum = 0.0f;

    #pragma unroll
    for (int k = 0; k < Items; k++) {
        values[k] = __expf(values[k] - maximum);
        exp_sum += values[k];
    }
    exp_sum = block_sum(exp_sum);
    

    // 如果 block 个数大于1个，就不能直接处理
    if (gridDim.x > 1) {
        if (threadIdx.x == 0) {
            tile_stats[blockIdx.x] = {maximum, exp_sum};
        }
        return ;
    }

    // 3. 处理最后结果
    const float inv_sum = 1.0f / exp_sum;

    #pragma unroll
    for (int k = 0; k < Items; k++) {
        const int i = first + blockDim.x * k;
        if (i < N) {
            output[i] = values[k] * inv_sum;
        }
    }

}

__global__ void total_softmax(const float* input, float* output, int N,
                            TileStats* tile_stats, int tiles) {
    const int tid = threadIdx.x;

    const TileStats local = tid < tiles ? tile_stats[tid] : TileStats{-CUDART_INF_F, 0.0f};

    // 把各个 tile 的数据汇总
    const float global_max = block_max(local.maximum);
    const float contribution = local.exp_sum * __expf(local.maximum - global_max);
    const float inv_sum = 1.0f / block_sum(contribution);

    const int first = blockIdx.x * (TILE_SIZE) + tid;
    
    #pragma unroll
    for (int k = 0; k < TILE_ITEMS; k++) {
        const int i = first + k * TILE_THEADS;
        if (i < N) {
            output[i] = __expf(input[i] - global_max) * inv_sum;
        }
    }
}


template <int Items>
inline void launch_single_softmax(const float* input, float* output, int N) {
    const int warps = CEIL(N, WARP_SIZE * Items);
    block_softmax<Items><<<1, warps*WARP_SIZE>>>(input, output, N);
}


void solve(const float* input, float* output, int N) {

    if (N <= 1024) {
        launch_single_softmax<4>(input, output, N);
        return;
    }

    if (N <= MAX_BLCOK_THREADS * 16) {
        launch_single_softmax<16>(input, output, N);
        return;
    }

    const int tiles = CEIL(N, TILE_SIZE);
    static thread_local TileSpace scratch;

    block_softmax<TILE_ITEMS><<<tiles, TILE_THEADS>>>(input, output, N, scratch.data);
    total_softmax<<<tiles, TILE_THEADS>>>(input, output, N, scratch.data, tiles);
}
