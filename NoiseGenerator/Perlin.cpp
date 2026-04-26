#include <cassert>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include <iostream>
#include <fstream>
#include <unistd.h>

using namespace std;
class Perlin{
public:
    Perlin(){
        // for(int i=0;i<512;i++) {
        //     p[i] = permutation[i%256];
        // }
    }

    double perlin(vector<double> point, vector<int> repeat={-1,-1,-1}){
        auto& p = permutation;
        assert(point.size()==3);
        assert(repeat.size()==3);
        // vector<double> point = {x, y, z};
        // vector<int> repeat = {repeatX, repeatY, repeatZ};

        int dim = point.size();
        vector<int> pointI(dim);
        vector<double> pointF(dim);
        vector<double> uvw(dim);
        for(int i=0;i<point.size();i++){
            point[i] = boundByRepeat(point[i], repeat[i]);
            pointI[i] = (int)point[i] & 255;
            pointF[i] = point[i] - pointI[i];
            uvw[i] = fade(pointF[i]);//改善柏林噪声算法的fade函数
        }

        
        //--输入pointI，获得正方体8个顶点上的梯度向量
        int cube[2][2][2];
        for(int i=0;i<2;i++){
            for(int j=0;j<2;j++){
                for(int k=0;k<2;k++){
                    //计算每个顶点上的随机梯度哈希。
                    cube[i][j][k] = p[p[p[  add(pointI[0], i, repeat[0])  ]+    add(pointI[1],j, repeat[1]) ]+    add(pointI[2],k, repeat[2]) ];
                }
            }
        }
        //--

        //--使用梯度向量进行插值，得到pointF上的值。
        double yo[2];
        for(int k=0;k<2;k++){
            double xo[2];
            for(int j=0;j<2;j++){
                double ab[2];
                for(int i=0;i<2;i++){
                    //(i,j,k)处的梯度向量由哈希值cube[i][j][k]决定，在12个梯度中取一个：(1,1,0),(-1,1,0),(1,-1,0),(-1,-1,0), (1,0,1),(-1,0,1),(1,0,-1),(-1,0,-1), (0,1,1),(0,-1,1),(0,1,-1),(0,-1,-1)
                    //通过grad对8个顶点中的一个点的梯度向量和距离向量求点积
                    ab[i] = grad(cube[i][j][k], pointF[0]-i, pointF[1]-j, pointF[2]-k);
                }
                xo[j] = lerp(ab[0], ab[1], uvw[0]);//将x方向上的两个影响值作插值。
            }
            yo[k] = lerp(xo[0], xo[1], uvw[1]);//将x方向上插值过的影响值再在y方向上插值
        }
        double zo = lerp(yo[0], yo[1], uvw[2]);//将x、y方向上插值过的影响值再在z方向上插值

        return (zo+1)/2; // For convenience we bind the result to 0 - 1 (theoretical min/max before is [-1, 1])
    }

    double perlin(vector<double> point, double frequency, double amplitude, vector<double> repeat){
        assert(point.size()==3);
        assert(repeat.size()==3);
        vector<int> repeati(3);
        for(int i=0;i<3;i++){
            int ri = repeat[i];
            if(ri < 0){
                repeati[i] = repeat[i];
            }else{
                if(frequency*ri-(int)floor(frequency*ri) > 1e-5){
                    char out[128];
                    sprintf(out, "Warn: repeat is invalid. initFrequency*repeat must be an integer but equals %f.\n", frequency*ri);
                    throw std::logic_error(out);
                }
                repeati[i] = repeat[i]*frequency;
            }

            point[i] = point[i]*frequency;
        }
        
        return perlin(point, repeati) * amplitude;
    }

    /*octaves是倍频数
    persistence是低频放大倍数*/
    double OctavePerlin(vector<double> point, int octaves, double persistence, double initFrequency = 1, double initAmplitude = 1, vector<double> repeat={-1,-1,-1}) {
        double total = 0;
        double frequency = initFrequency;
        double amplitude = initAmplitude;
        double maxValue = 0;  // Used for normalizing result to 0.0 - 1.0
        
        for(int i=0;i<octaves;i++) {
            total += perlin(point, frequency, amplitude, repeat);

            maxValue += amplitude;

            amplitude *= persistence;
            frequency *= 2;
        }

        return total/maxValue;
    }



private:
    
    double grad(int hash, double x, double y, double z) {
        int h = hash & 15;                                    // Take the hashed value and take the first 4 bits of it (15 == 0b1111)
        double u = h < 8 /* 0b1000 */ ? x : y;                // If the most significant bit (MSB) of the hash is 0 then set u = x.  Otherwise y.

        double v;                                             // In Ken Perlin's original implementation this was another conditional operator (?:).  I
                                                            // expanded it for readability.

        if(h < 4 /* 0b0100 */)                                // If the first and second significant bits are 0 set v = y
            v = y;
        else if(h == 12 /* 0b1100 */ || h == 14 /* 0b1110*/)  // If the first and second significant bits are 1 set v = x
            v = x;
        else                                                  // If the first and second significant bits are not equal (0/1, 1/0) set v = z
            v = z;

        return ((h&1) == 0 ? u : -u)+((h&2) == 0 ? v : -v); // Use the last 2 bits to decide if u and v are positive or negative.  Then return their addition.
    }

    double boundByRepeat(double x, int repeat){
        if(repeat > 0){
            x = x - floor(x/repeat)*repeat;
        }
        return x;
    }

    double fade(double x){
        return x * x * x * (x * (x * 6 - 15) + 10);
    }

    int add(int num, int n, int repeat) {
        num+=n;
        if (repeat > 0) num %= repeat;

        return num;
    }

    double lerp(double a, double b, double x) {
        return a + x * (b - a);
    }


    static constexpr int permutation[] = { 151,160,137,91,90,15,                 // Hash lookup table as defined by Ken Perlin.  This is a randomly
        131,13,201,95,96,53,194,233,7,225,140,36,103,30,69,142,8,99,37,240,21,10,23,    // arranged array of all numbers from 0-255 inclusive.
        190, 6,148,247,120,234,75,0,26,197,62,94,252,219,203,117,35,11,32,57,177,33,
        88,237,149,56,87,174,20,125,136,171,168, 68,175,74,165,71,134,139,48,27,166,
        77,146,158,231,83,111,229,122,60,211,133,230,220,105,92,41,55,46,245,40,244,
        102,143,54, 65,25,63,161, 1,216,80,73,209,76,132,187,208, 89,18,169,200,196,
        135,130,116,188,159,86,164,100,109,198,173,186, 3,64,52,217,226,250,124,123,
        5,202,38,147,118,126,255,82,85,212,207,206,59,227,47,16,58,17,182,189,28,42,
        223,183,170,213,119,248,152, 2,44,154,163, 70,221,153,101,155,167, 43,172,9,
        129,22,39,253, 19,98,108,110,79,113,224,232,178,185, 112,104,218,246,97,228,
        251,34,242,193,238,210,144,12,191,179,162,241, 81,51,145,235,249,14,239,107,
        49,192,214, 31,181,199,106,157,184, 84,204,176,115,121,50,45,127, 4,150,254,
        138,236,205,93,222,114,67,29,24,72,243,141,128,195,78,66,215,61,156,180,
    151,160,137,91,90,15,
   131,13,201,95,96,53,194,233,7,225,140,36,103,30,69,142,8,99,37,240,21,10,23,
   190, 6,148,247,120,234,75,0,26,197,62,94,252,219,203,117,35,11,32,57,177,33,
   88,237,149,56,87,174,20,125,136,171,168, 68,175,74,165,71,134,139,48,27,166,
   77,146,158,231,83,111,229,122,60,211,133,230,220,105,92,41,55,46,245,40,244,
   102,143,54, 65,25,63,161, 1,216,80,73,209,76,132,187,208, 89,18,169,200,196,
   135,130,116,188,159,86,164,100,109,198,173,186, 3,64,52,217,226,250,124,123,
   5,202,38,147,118,126,255,82,85,212,207,206,59,227,47,16,58,17,182,189,28,42,
   223,183,170,213,119,248,152, 2,44,154,163, 70,221,153,101,155,167, 43,172,9,
   129,22,39,253, 19,98,108,110,79,113,224,232,178,185, 112,104,218,246,97,228,
   251,34,242,193,238,210,144,12,191,179,162,241, 81,51,145,235,249,14,239,107,
   49,192,214, 31,181,199,106,157,184, 84,204,176,115,121,50,45,127, 4,150,254,
   138,236,205,93,222,114,67,29,24,72,243,141,128,195,78,66,215,61,156,180
   };
    //int p[512];
};




int main(){
    Perlin pl;
    double repeatX = 50;
    double repeatY = 50;
    
    auto fine_fd = fopen("fperlin.txt", "w");
    auto coarse_fd = fopen("cperlin.txt", "w");

    vector<double> repeat = {repeatX, repeatY,-1};
    for(int i=0;i<repeatX;i++){
        for(int j=0;j<repeatY;j++){
            for(int k=0;k<50;k+=1){
                vector<double> point = {i*1.0, j*1.0, k*1.0};
                double ct = pl.OctavePerlin(point, 3, 0.5, 0.02, 1, repeat);
                double ft = pl.OctavePerlin(point, 4, 0.5, 0.06, 1, repeat);
                //double ct = pl.perlin(i, j, k, 0.05, 4);
                //double ft = pl.perlin(i, j, k, 0.5);
                //double t = pl.perlin(i, j, k);
                string fdata = to_string(ft) + '\n';
                string cdata = to_string(ct) + '\n';
                fwrite(fdata.c_str(), fdata.size(), 1, fine_fd);
                fwrite(cdata.c_str(), cdata.size(), 1, coarse_fd);
            }
        }
    }
}

