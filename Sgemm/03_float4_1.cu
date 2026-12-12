//float4增加访存速度
//解决4-way bank conflict
#include <cmath>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <stdio.h>
#include <cuda_runtime.h>
#include <iostream>
#define A(i,j) a[(i)*n+(j)]

void random_matrix(int m,int n,float*a)
{
    for(int i=0;i<m;i++)
        for(int j=0;j<n;j++)
#if 1
            A(i,j) = 2.0*(float)drand48()-1.0;//drand48() 产生 [0.0, 1.0) 的随机数
#else
            A(i,j)=(j-i)%3;
#endif
}

float check(int m,int n,float *a,float *b)
{
    float max_diff = 0.0,diff=0.0;
    for(int i=0;i<m;i++)
    {
        for(int j=0;j<n;j++)
        {
            diff = abs(a[i*n+j]-b[i*n+j]);
            max_diff = max(max_diff,diff);
            if(max_diff>0.05f)
            {
                printf("\n error\n");
                return max_diff;
            }
        }
    }
    return max_diff;
}
void cpu_sgemm(float *A_ptr,float *B_ptr, float *C_ptr,const int M, const int N ,const int K) // M*K  K*N  M*N
{
    //遍历结果矩阵的每一个元素
    for(int i=0;i<M;i++)
    {
        for(int j=0;j<N;j++)
        {
            for(int idx=0;idx<K;idx++)
            {
                C_ptr[i*N+j]+=A_ptr[i*K+idx]*B_ptr[idx*N+j];
            }
        }
    }
    return ;
}

//一次性搬运连续存放的4个float
//计算还是按照原来4*1的格局进行计算
template<int TILE>
__global__  void  sgemm_v3_float4(
    float *A,float *B,float *C,
    const int m,const int n,const int k)
{
    __shared__ __align__(16) float As[TILE][TILE];
    __shared__ __align__(16) float Bs[TILE][TILE];
    
    int thread_id = threadIdx.y*blockDim.x+threadIdx.x;
    int threads_per_block = blockDim.y*blockDim.x;

    int row_base = blockIdx.y*TILE;
    int col_base = blockIdx.x*TILE;
    
    //每个线程负责计算四条横带中的同一位置
    const int tile_row = thread_id / TILE;
    const int tile_col = thread_id % TILE;
    const int row_step = threads_per_block / TILE;
    float sum0 = 0.f;
    float sum1 = 0.f;
    float sum2 = 0.f;
    float sum3 = 0.f;

    const int idx = thread_id*4;
    //在一个TILE块内
    const int r = idx/TILE;
    const int c = idx%TILE;
    //搬运A B 数据一次搬运4个连续的float
    for(int tile_idx=0;tile_idx*TILE<k;tile_idx++)
    {
        int k_base = tile_idx*TILE;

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
        //合并成一条128-bit即16B写入指令。
        //shared memory最多128B,因此一次事务最多有8个lane进行操作,
        //正好对应bank0-31,一次事务内不会出现bank conflict
        *reinterpret_cast<float4*>(&As[r][c]) = a;
        *reinterpret_cast<float4*>(&Bs[r][c]) = b;
    
        //搬运完毕
        __syncthreads();

        for(int i=0;i<TILE;i++)
        {
            sum0 += As[tile_row][i]*Bs[i][tile_col];
            sum1 += As[tile_row+row_step][i]*Bs[i][tile_col];
            sum2 += As[tile_row+2*row_step][i]*Bs[i][tile_col];
            sum3 += As[tile_row+3*row_step][i]*Bs[i][tile_col];
        }
        __syncthreads();
    }
    const int row = row_base + tile_row;
    const int col = col_base + tile_col;
    if(row<m&&col<n)C[row*n+col]=sum0;
    if(row+row_step<m&&col<n)C[(row+row_step)*n+col]=sum1;
    if(row+2*row_step<m&&col<n)C[(row+2*row_step)*n+col]=sum2;
    if(row+3*row_step<m&&col<n)C[(row+3*row_step)*n+col]=sum3;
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
    constexpr int BLOCK = TILE/2; 
    //一个线程负责四个位置的计算
    dim3 block(BLOCK,BLOCK);
    dim3 grid((n+TILE-1)/TILE,(m+TILE-1)/TILE);
    sgemm_v3_float4<TILE><<<grid,block>>>(matrix_A_device,matrix_B_device,matrix_C_device,m,n,k);

    cudaMemcpy(matrix_C_host_gpu_calc,matrix_C_device,mem_size_C,cudaMemcpyDeviceToHost);

    float diff = check(m,n,matrix_C_host_cpu_calc,matrix_C_host_gpu_calc);

    std::cout << "sgemm_v3_float4: " << diff << std::endl;
    free(matrix_A_host);
    free(matrix_B_host);
    free(matrix_C_host_cpu_calc);
    free(matrix_C_host_gpu_calc);

    cudaFree(matrix_A_device);
    cudaFree(matrix_B_device);
    cudaFree(matrix_C_device);

    return 0;
}

