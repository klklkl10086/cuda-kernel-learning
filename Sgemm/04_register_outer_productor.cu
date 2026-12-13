//使用register模拟二级缓存
//让一个thread复用shared memroy获取的数据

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
//每个线程负责4*4的答案区域
template<int TILE>
__global__  void  sgemm_v4_outer_product(
    float *A,float *B,float *C,
    const int m,const int n,const int k)
{
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    //计算要搬运的数据坐标
    int thread_id = threadIdx.y*blockDim.x+threadIdx.x;
    int threads_per_block = blockDim.y*blockDim.x;
    
    int row_base = blockIdx.y*TILE;
    int col_base = blockIdx.x*TILE;

    //每个线程负责C矩阵TILE块内的4*4区域
    //TILE块内的坐标
    int local_row = threadIdx.y*4;
    int local_col = threadIdx.x*4;

    //寄存器累加计算结果
    float acc[4][4]={0.0f};

    //1. 搬运A B 数据 Global Memory -> Shared Memory
    for(int tile_idx=0;tile_idx*TILE<k;tile_idx++)
    {
        int k_base = tile_idx*TILE;
        for (int idx = thread_id; idx < TILE * TILE; idx += threads_per_block) 
        {
            const int r = idx / TILE;
            const int c = idx % TILE;

            const int a_row = row_base + r;
            const int a_col = k_base + c;
            const int b_row = k_base + r;
            const int b_col = col_base + c;

            As[r][c] = a_row < m && a_col < k ? A[a_row * k + a_col] : 0.0f;
            Bs[r][c] = b_row < k && b_col < n ? B[b_row * n + b_col] : 0.0f;
        }
        
        //搬运完毕进行计算
        __syncthreads();
       for(int kk=0;kk<TILE;kk++)
       {
         float a_tmp[4],b_tmp[4];
         //取出As的一列 Bs一行
         //相当于把 4 个 A 和 4 个 B 两两组合，产生 16 次计算。
         for(int i=0;i<4;i++)
         {
            a_tmp[i] = As[local_row+i][kk];
            b_tmp[i]=Bs[kk][local_col+i];
         }
        //计算4*4矩阵
        for(int i=0;i<4;i++)
        {
            for(int j=0;j<4;j++)
            {
                acc[i][j] +=a_tmp[i]*b_tmp[j];
            }
        }
       }
       
        __syncthreads();
       // Register -> Global Memory
        
    }
    for(int i=0;i<4;i++)
    {
        for(int j=0;j<4;j++)
        {
            int row = row_base + local_row + i;
            int col = col_base + local_col + j;

            if(row<m&&col<n)
            {
                C[row*n+col] = acc[i][j];
            }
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

    float diff = check(m,n,matrix_C_host_cpu_calc,matrix_C_host_gpu_calc);

    std::cout << "4x4: " << diff << std::endl;
    free(matrix_A_host);
    free(matrix_B_host);
    free(matrix_C_host_cpu_calc);
    free(matrix_C_host_gpu_calc);

    cudaFree(matrix_A_device);
    cudaFree(matrix_B_device);
    cudaFree(matrix_C_device);

    return 0;
}
