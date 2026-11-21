#include <vector>
#include <chrono>
#include <iostream>
using namespace std;
int main(){
    const size_t N = 20'000'000;
    int repetitions = 10;
    double scalar = 3.0;
    vector<double> A(N);
    vector<double> D(N);
    vector<double> B(N,1);
    vector<double> C(N,2);

    auto start = chrono::steady_clock::now();
    for (int r = 0; r < repetitions; r++) {
        if (r % 2 == 0) {
            for(size_t i = 0; i < N; i++){
                A[i] = B[i] + scalar * C[i];
            }
        }
        else {
            for(size_t i = 0; i < N; i++){
                D[i] = B[i] + scalar * C[i];
            }
        }
        asm volatile("" ::: "memory"); //barrier to keep this assembly instruction, so that compiler doesnt ignroe

    }
    auto end = chrono::steady_clock::now();

    chrono::duration<double> elapsed = end - start;
    double seconds = elapsed.count();
    cout << "Time taken: " << seconds << " seconds\n";
    double bandwidth = (N * 24.0 * repetitions) / (seconds * 1e9);
    cout << "bandwidth: " << bandwidth << "GB/s\n";
    double checksumA = 0.0;
    double checksumD = 0.0;
    for(size_t i = 0; i < N; i++){
        checksumA += A[i];
        checksumD += D[i];

    }
    cout <<"checksumA: " << checksumA << endl;
    cout <<"checksumD: " << checksumD << endl;

    return 0;
}








//usign a standart stream style triad benchmark
//A[i] = B[i] + s * C[i]
//3 mem operations per element


/*#include<bits/stdc++.h>
int main(){
    
    std::cout <<  sizeof(double);
}*/

/*
let number of elements be n, time taken be t
data transfered = n*24 bytes
bandwidth = n*24/t
*/


// why use checksum??
//to prevent "compiler dead store elimination"
//The compiler notices the written array is never read before 
//being overwritten in the next iteration or freed after the timer stops.
//DSE eliminates the store instructions entirely.
//checksum makes the result observable

// getting mem_bandwith greater than theoretical bandwidth, due to compiler optimisation (we have repeated loop where only final iteration matters)
//solution scalar  = 3 + r (now each iteration diff scalar)