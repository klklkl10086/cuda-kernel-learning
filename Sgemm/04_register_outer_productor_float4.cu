/*
使用float4 load Bs到register
*/
#include <cmath>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <stdio.h>
#include<cuda_runtime.h>
#include "tool_function.cuh"
//每个线程负责4*4的答案区域
template<int TILE>
__global__  void  sgemm_v4_outer_product(
    float *A,float *B,float *C,
    const int m,const int n,const int k)
{
    __shared__ __align__(16)float As[TILE][TILE];
    __shared__ __align__(16) float Bs[TILE][TILE];
    //计算要搬运的数据坐标
    int thread_id = threadIdx.y*blockDim.x+threadIdx.x;
    int row_base = blockIdx.y*TILE;
    int col_base = blockIdx.x*TILE;

    //每个线程负责C矩阵TILE块内的4*4区域
    //TILE块内的坐标
    int local_row = threadIdx.y*4;
    int local_col = threadIdx.x*4;
    //一次搬运四个
   
    //寄存器累加计算结果
    float acc[4][4]={0.0f};

    //1. 搬运A B 数据 Global Memory -> Shared Memory
    for(int tile_idx=0;tile_idx*TILE<k;tile_idx++)
    {
        const int stride = blockDim.x * blockDim.y * 4;
        int k_base = tile_idx*TILE;
        for(int idx = thread_id * 4;idx<TILE * TILE;idx+=stride)
        {
            int r = idx/TILE, c = idx % TILE;
            const int a_row = row_base + r;
            const int a_col = k_base+c;
            const int b_row = k_base + r;
            const int b_col = col_base + c;

            float4 a = make_float4(0.f,0.f,0.f,0.f);
            float4 b = make_float4(0.f,0.f,0.f,0.f);

            if(a_row<m&&a_col+3<k){
                a = *reinterpret_cast<const float4*>(A+a_row*k+a_col);
                //把一个指针重新解释为指向 const float4 的指针。
            }
            if(b_row<k&&b_col+3<n){
                b = *reinterpret_cast<const float4*>(B+b_row*n+b_col);
            }
            *reinterpret_cast<float4*>(&As[r][c]) = a;
            *reinterpret_cast<float4*>(&Bs[r][c]) = b;
        }
        
        //搬运完毕进行计算
        __syncthreads();
        #pragma unroll 4
       for(int kk=0;kk<TILE;kk++)
       {
         float a_tmp[4];
         float4 b = make_float4(0.f,0.f,0.f,0.f);
         b = *reinterpret_cast<const float4*>(&Bs[kk][local_col]);
         
         for(int i=0;i<4;i++)
         {
            a_tmp[i] = As[local_row+i][kk];
            //线程(4,4),会访问4个不同的地址
            //但是bank映射到同一个
            //循环展开使得一个线程会取出连续的4个float,因此16个线程会分成2次事务
            //产生2路冲突即一次事务访问同一个bank的2个不同的地址
         }
        
        for(int i=0;i<4;i++)
        {
            acc[i][0] +=a_tmp[i]*b.x;
            acc[i][1] +=a_tmp[i]*b.y;
            acc[i][2] +=a_tmp[i]*b.z;
            acc[i][3] +=a_tmp[i]*b.w;
        }
       }
       
        __syncthreads();
       
        
    }
    // Register -> Global Memory
    #pragma unroll 4
    for(int i=0;i<4;i++)
    {
        int row = row_base + local_row + i;
        int col = col_base + local_col;
        if(row<m&&col+ 3<n)
        {
            *reinterpret_cast<float4 *>(&C[row*n+col]) = 
            make_float4(acc[i][0],acc[i][1],acc[i][2],acc[i][3]);
        }
    }
   
}




int main()
{
    const int m = 1000;
    const int n = 1300;
    const int k = 700;
    const size_t mem_size_A  = m * k * sizeof(float);
    const size_t mem_size_B  = k * n * sizeof(float);
    const size_t mem_size_C  = m * n * sizeof(float);

    float *matrix_A_host = (float*)malloc(mem_size_A); 
    float *matrix_B_host = (float*)malloc(mem_size_B);
    
    float *matrix_C_host_gpu_calc = (float*)malloc(mem_size_C); 
    float *matrix_C_host_cpu_calc = (float*)malloc(mem_size_C); 

    //随机初始化矩阵
    random_matrix(m,k,matrix_A_host);
    random_matrix(k,n,matrix_B_host);
    memset(matrix_C_host_cpu_calc,0,mem_size_C);
    memset(matrix_C_host_gpu_calc,0,mem_size_C);

    float *matrix_A_device,*matrix_B_device,*matrix_C_device;
    cudaMalloc((void**)&matrix_A_device,mem_size_A);
    cudaMalloc((void**)&matrix_B_device,mem_size_B);
    cudaMalloc((void**)&matrix_C_device,mem_size_C);

    cudaMemcpy(matrix_A_device,matrix_A_host,mem_size_A,cudaMemcpyHostToDevice);
    cudaMemcpy(matrix_B_device,matrix_B_host,mem_size_B,cudaMemcpyHostToDevice);

    cpu_sgemm(matrix_A_host,matrix_B_host,matrix_C_host_cpu_calc,m,n,k);

    constexpr int TILE = 16;
    constexpr int BLOCK = TILE/4; 
    //一个线程负责四个位置的计算
    dim3 block(BLOCK,BLOCK);
    dim3 grid((n+TILE-1)/TILE,(m+TILE-1)/TILE);
    sgemm_v4_outer_product<TILE><<<grid,block>>>(matrix_A_device,matrix_B_device,matrix_C_device,m,n,k);

    cudaMemcpy(matrix_C_host_gpu_calc,matrix_C_device,mem_size_C,cudaMemcpyDeviceToHost);

    check(m,n,matrix_C_host_cpu_calc,matrix_C_host_gpu_calc);

    free(matrix_A_host);
    free(matrix_B_host);
    free(matrix_C_host_cpu_calc);
    free(matrix_C_host_gpu_calc);

    cudaFree(matrix_A_device);
    cudaFree(matrix_B_device);
    cudaFree(matrix_C_device);

    return 0;
}
