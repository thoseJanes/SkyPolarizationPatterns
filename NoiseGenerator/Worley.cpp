
#include <stdio.h>
#include <cmath>
#include <vector>
#include <cstdlib>
#include <cstdlib>//rand() srand()
#include <ctime>
#include <random>//C++11随机数库
#include <chrono>//获取时间种子
#include <iostream>
#include <assert.h>


using namespace std;

class Worley{
public:
    Worley(int lx, int ly, int lz){
        dims = {lx, ly, lz};
        nodes = vector<vector<vector<vector<double>>>>(lx, vector<vector<vector<double>>>(ly, vector<vector<double>>(lz, vector<double>(3))));

        unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
        std::mt19937 generator(seed);//生成随机数引擎
        std::uniform_real_distribution<double> real_dist(0.0, 1.0);

        for(int i=0;i<lx;i++){
            for(int j=0;j<ly;j++){
                for(int k=0;k<lz;k++){
                    for(int x=0;x<3;x++){
                        double random_real = real_dist(generator);
                        //cout << random_real << endl;
                        nodes[i][j][k][x] = random_real;
                    }
                }
            }
        }
    }

    double worley(double x, double y, double z){
        vector<double> point = {x, y, z};
        int dim = point.size();

        vector<double> pointF(dim);
        vector<int> pointI(dim);
        for(int i=0;i<dim;i++){
            point[i] = point[i] - ((int)(point[i])/dims[i])*dims[i];
            pointI[i] = (int)point[i];
            pointF[i] = point[i] - pointI[i];
            
        }
        auto centerPoint = getPoint(pointI);
        double m = distance(centerPoint, pointF);
        
        for(int i=-1;i<=1;i++){
            for(int j=-1;j<=1;j++){
                for(int k=-1;k<=1;k++){
                    vector<int> offset = {i, j, k};

                    vector<int> tpPoint(dim);
                    for(int x=0;x<dim;x++){
                        tpPoint[x] = ((offset[x] + pointI[x] + dims[x]) % dims[x]);
                    }
                    auto centerPoint = getPoint(tpPoint);
                    for(int x=0;x<dim;x++){
                        centerPoint[x] += offset[x];
                    }
                    m = min(distance(centerPoint, pointF), m);
                }
            }
        }

        return m/sqrt(2);
    }

    double worley(double x, double y, double z, double scale){
        return worley(scale* x, scale* y, scale* z);
    }
private:
    double distance(vector<double> tgt, vector<double> p){
        double out;
        if(tgt.size() != p.size()){
            printf("size of p is different from tgt.");
            return -1;
        }
        for(int i=0;i<tgt.size();i++){
            out += pow(p[i] - tgt[i], 2);
        }
        return sqrt(out);
    }

    vector<double> getPoint(vector<int> gridPosition){
        assert(gridPosition.size()==3);

        return nodes[gridPosition[0]][gridPosition[1]][gridPosition[2]];
    }

    vector<vector<vector<vector<double>>>> nodes;
    vector<int> dims;
};



int main(){
    int dim = 50;
    double scale = 0.08;
    Worley wl(scale*dim,scale*dim,scale*dim);
    auto fd = fopen("worley.txt", "w");

    for(int i=0;i<dim;i++){
        for(int j=0;j<dim;j++){
            for(int k=0;k<dim;k++){
                double t = wl.worley(i, j, k, scale);
                string data = to_string(t) + '\n';
                fwrite(data.c_str(), data.size(), 1, fd);
            }
        }
    }
}
