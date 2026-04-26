#imports
import at3d.aerosol
import at3d.rayleigh
import at3d.medium
import at3d.mie
import at3d.size_distribution
import at3d.surface
import at3d.source
import at3d.configuration
import at3d.solver
import at3d.sensor
import at3d.grid
import at3d.checks
import at3d.gradient
import at3d.optimize
import at3d.space_carve
import at3d.util
import at3d.uncertainties
import at3d.callback
import at3d.containers
import at3d.parallel
import at3d.exceptions
import at3d.regularization
import at3d.generate
import at3d.transforms
import at3d.initialization
import at3d.preprocessing
import at3d.visualization
import numpy as np
import xarray as xr
from collections import OrderedDict
import pylab as py

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt


#
def makeBarrier(shape, decay, n):
    barrier = np.zeros(shape)
    barrier_start = -decay*n
    assert(n*2 <= shape[-1])
    for i in range(barrier.shape[-1]):
        barrier[:,:,i] = barrier_start
        barrier[:,:,barrier.shape[-1]-i-1] = barrier_start
        barrier_start+=decay
        if barrier_start==0:
            break
    return np.exp(barrier)
#光学属性计算相关函数
def getOpticalDepth(medium):
    return (0.5*(medium.extinction[..., 1:].data + medium.extinction[..., :-1].data)*(medium.z[..., 1:].data - medium.z[..., :-1].data)).sum(axis=-1)
def getStdOfOpticalDepth(medium):
    return np.sqrt(((getOpticalDepth(medium) - getMeanOpticalDepth(medium))**2).sum(axis=(0,1)))
def getMeanOpticalDepth(medium, mask=None):
    """mask为true处不需要计算"""
    meanOpticalDepth = (0.5*(medium.extinction[..., 1:].data + medium.extinction[..., :-1].data)*(medium.z[..., 1:].data - medium.z[..., :-1].data)).mean(axis=(0, 1)).sum(axis=-1)
    if type(mask) != type(None):
        return meanOpticalDepth*mask.size/(mask.size-np.sum(mask))
    return meanOpticalDepth
def scaleOpticalDepth(optical_properties, cod, reference_wavelength, mask=None):#调整光学厚度
    reference_cod = cod
    rate = reference_cod/getMeanOpticalDepth(optical_properties[reference_wavelength], mask)
    for opp in optical_properties.values():
        opp.extinction.values *= rate
def normalizeNoise(data):
    return (data-np.min(data))/(np.max(data)-np.min(data))

#绘图函数
import matplotlib.pyplot as plt
from typing import Dict,List
class dataListInfo:
    dataList:List = []
    axisLable:str = ''
    curveLegend:str = ''
    color:str = ''
    def __init__(self, data, lineWidth=1, color='', axisLabel='', curveLegend=''):
        self.dataList = data
        self.axisLable = axisLabel
        self.curveLegend = curveLegend
        self.lineWidth = lineWidth
        self.color = color
        self.lineType = '-'
    def setLineType(self, lineType):
        self.lineType = lineType
def doubleYPlot(xlist:List, yListInfo1:dataListInfo, yListInfo2:dataListInfo, axis, xlabel=None):
    yListInfo = [yListInfo1, yListInfo2]
    colors = [yListInfo[0].color, yListInfo[1].color]
    if not axis:
        axis = plt.subplot()
        if xlabel:
            axis.set_xlabel(xlabel)
    # axis.set_xlabel(xlabel)#不清楚原因，无法在这个函数内设置xlabel
    axises = [None, None]
    axises[0] = axis
    axises[1] = axises[0].twinx()
    axis.set_ybound(lower=0)
    #axis.set_ylim(bottom=0, top=max(yListInfo1.dataList))
    #axises[1].set_ylim(bottom=0, top=max(yListInfo2.dataList))
    
    for sq in range(2):
        yi = yListInfo[sq]
        if(yi.curveLegend != ''):
            axises[sq].plot(xlist, yi.dataList, colors[sq][0]+yi.lineType, linewidth=yi.lineWidth, label = yi.curveLegend)
        else:
            axises[sq].plot(xlist, yi.dataList, colors[sq][0]+yi.lineType, linewidth=yi.lineWidth)
        axises[sq].set_ylabel('{}'.format(yi.axisLable), color=colors[sq])
    
        if(colors[sq] != ''):
            axises[sq].spines['right'].set_color(colors[sq])
            axises[sq].yaxis.label.set_color(colors[sq])
            axises[sq].tick_params(axis='y', colors=colors[sq])
        if(yi.curveLegend != ''):
            axises[sq].legend(loc = 'upper right')
    plt.plot()


#非均匀云层相关类
class CloudNoise:
    def __init__(self, dencity_noise, reff, veff, generator=None, reference_wavelength = None, gen_inhomo_curve=True):
        '''传入的noise必须能够正确描述分布特征'''
        self.noise = dencity_noise
        self.tol_noise = self.noise.sum(axis=-1)
        self.reff = reff
        self.veff = veff
        self.deltax = 0.04
        self.deltay = 0.04
        self.deltaz = 0.04
        if type(reff) == type(0.0) or type(reff) == type(0):
            self.reff = np.full_like(self.noise, 18)
        elif type(reff) != type(dencity_noise) or reff.shape() != dencity_noise.shape():
            raise KeyError("parameter reff is invalid")
        if type(veff) == type(0.0) or type(veff) == type(0):
            self.veff = np.full_like(self.veff, 18)
        elif type(veff) != type(dencity_noise) or veff.shape() != dencity_noise.shape():
            raise KeyError("parameter veff is invalid")
        self.reference_wavelength = reference_wavelength
        self.generator = generator
        if gen_inhomo_curve:
            self.inhomo_precentile = []
            self.inhomo_value = []
            self.inhomo_coverage = []
            for i in range(90):
                self.inhomo_precentile.append(i)
                tmp_noise = self.getNoiseOn(i)
                self.inhomo_value.append(self.getCloudOpticalParam(tmp_noise, 'Inhomogeneity'))
                self.inhomo_coverage.append(np.sum(np.sum(tmp_noise, axis=-1)<1e-5)/(tmp_noise.shape[0]*tmp_noise.shape[1]))
    def getCoverageOn(self, percentile):
        """调整覆盖率。percentile为100是覆盖率为0,覆盖率100%是percentile为0"""
        clip_value = np.percentile(self.tol_noise, percentile)
        clip_noise = (1-clip_value/self.tol_noise[:,:,np.newaxis])*self.noise
        clip_noise[clip_noise < 0] = 0
        return clip_noise
    def getNoiseOn(self, percentile):#调整不均匀性，所有噪声都降低一个数量。调整不均匀性需要先绘制出不均匀性曲线，根据曲线确定选择的值。垂直厚度不会影响水平不均匀性。
        cut_value = np.percentile(self.noise, percentile)
        cut_noise = self.noise - cut_value
        cut_noise[cut_noise < 0] = 0
        return cut_noise
    def getNoiseOnInhomo(self, inhomo):
        if inhomo < self.inhomo_value[0] or inhomo > self.inhomo_value[-1]:
            raise KeyError("inhomo can't be infered from inhomo curve generated.")
        
        return self.getNoiseOn(np.interp(inhomo, self.inhomo_value, self.inhomo_precentile))
    def getNoise(self):
        return self.noise
    def paintInhomoCurve(self):
        axis = plt.subplot()
        axis.set_xlabel('Precentile')

        colors = ['blue', 'red']
        lineWidth = [1, 1]
        axisLabels = ['Inhomogeneity', 'Coverage']
        dataInfo = [None for _ in range(2)]
        data = [self.inhomo_value, self.inhomo_coverage]
        label = ['Inhomogeneity', 'Coverage']
        lineType = ['s-', 'd-']
        for tp in range(2):
            dataInfo[tp] = dataListInfo(data[tp], color=colors[tp], axisLabel=axisLabels[tp], curveLegend=label[tp], lineWidth=lineWidth[tp])
            dataInfo[tp].setLineType(lineType[tp])
        yListInfo = dataInfo
        colors = [yListInfo[0].color, yListInfo[1].color]

        axises = [None, None]
        axises[0] = axis
        axises[1] = axises[0].twinx()
        axis.set_xlim(0, 100)
        #axis.set_ylim(bottom=0, top=max(yListInfo1.dataList))
        #axises[1].set_ylim(bottom=0, top=max(yListInfo2.dataList))
        
        for sq in range(2):
            yi = yListInfo[sq]
            if(yi.curveLegend != ''):
                axises[sq].plot(self.inhomo_precentile, yi.dataList, colors[sq][0]+yi.lineType, linewidth=yi.lineWidth, label = yi.curveLegend)
            else:
                axises[sq].plot(self.inhomo_precentile, yi.dataList, colors[sq][0]+yi.lineType, linewidth=yi.lineWidth)
            axises[sq].set_ylabel('{}'.format(yi.axisLable), color=colors[sq])
        
            if(colors[sq] != ''):
                axises[sq].spines['right'].set_color(colors[sq])
                axises[sq].yaxis.label.set_color(colors[sq])
                axises[sq].tick_params(axis='y', colors=colors[sq])
            if(yi.curveLegend != ''):
                axises[sq].legend(frameon=False)
        plt.plot()

    def getCloudOpticalParam(self, noise, param):
        cloud_scatterer = xr.Dataset(
            {"density":(["x",'y','z'], noise),
            "reff":(["x",'y','z'], np.full_like(noise, 18)),
            "veff":(["x",'y','z'], np.full_like(noise, 0.1)),
            "delx":self.deltax,
            "dely":self.deltay},
            coords={
                'x':[self.deltax*i for i in range(noise.shape[0])],
                'y':[self.deltay*i for i in range(noise.shape[1])],
                'z':[self.deltaz*i for i in range(noise.shape[2])],
            }
        )
        optical_properties = self.generator(cloud_scatterer)
        if param == 'Inhomogeneity':
            return getStdOfOpticalDepth(optical_properties[self.reference_wavelength])/getMeanOpticalDepth(optical_properties[self.reference_wavelength])
        elif param == 'MeanOpticalDepth':
            return getMeanOpticalDepth(optical_properties[self.reference_wavelength])
        else:
            raise KeyError('parameter type is not provided')
    #即使要压缩z轴，也得有压缩空间呀。需要对应的网格，或者更加细致的网格。但是可以固定噪声层数。
    #首先获取标准情况下，需要压缩的长度。然后再进行压缩。
    def getCloudScattererOnOpticalDepth(self, noise, target_cod, altitude):
        # noise = self.cutNoiseOn(self.noise.copy(), percentile)
        # cut_noise[0, :, :] = 0
        # cut_noise[:, 0, :] = 0
        # cut_noise[-1:, :, :] = 0
        # cut_noise[:, -1:, :] = 0
        cod = self.getCloudOpticalParam(noise, 'MeanOpticalDepth')
        rate = target_cod/cod
        #创建云层
        cloud_scatterer = xr.Dataset(
            {"density":(["x",'y','z'], noise),
            "reff":(["x",'y','z'], np.full_like(noise, 18)),
            "veff":(["x",'y','z'], np.full_like(noise, 0.1)),
            "delx":self.deltax,
            "dely":self.deltay},
            coords={
                'x':[self.deltax*i for i in range(noise.shape[0])],
                'y':[self.deltay*i for i in range(noise.shape[1])],
                'z':[altitude+self.deltaz*i*rate for i in range(noise.shape[2])],
            }
        )
        return cloud_scatterer# 因为后面还要修改，因此这里用深度拷贝防止使用缓存
    def getCloudScatterer(self, noise, altitude):
        '''这种情况下需要在得到光学属性后进行消光的scale'''
        cloud_scatterer = xr.Dataset(
            {"density":(["x",'y','z'], noise),
            "reff":(["x",'y','z'], np.full_like(noise, 18)),
            "veff":(["x",'y','z'], np.full_like(noise, 0.1)),
            "delx":self.deltax,
            "dely":self.deltay},
            coords={
                'x':[self.deltax*i for i in range(noise.shape[0])],
                'y':[self.deltay*i for i in range(noise.shape[1])],
                'z':[altitude+self.deltaz*i for i in range(noise.shape[2])],
            }
        )
        return cloud_scatterer# 因为后面还要修改，因此这里用深度拷贝防止使用缓存
    # interval = 100
# percentiles = [i*100.0/interval for i in range(interval)]
# inhomos = []
# for i in range(interval):
#     optical_properties = getCloudScatterer(cut_noise, percentiles[i])
#     inhomo = getStdOfOpticalDepth(optical_properties[reference_wavelength])/getMeanOpticalDepth(optical_properties[reference_wavelength])
#     # 通过云层的lwc、reff、veff作为输入，定义粒子尺度分布参数、mie散射矩阵作为生成器，生成不同波长的光学属性
#     inhomos.append(inhomo)



import copy
#格式化函数
def getSavedName(instrument, wavelength, solve_param_dict):
    cloud_target_cod=solve_param_dict['cloud_target_cod']
    cloud_altitude=solve_param_dict['cloud_altitude']
    cloud_type=solve_param_dict['cloud_type']
    cloud_inhomogeneity=solve_param_dict['cloud_inhomogeneity']
    cloud_coverage=solve_param_dict['cloud_coverage']
    solar_mu=solve_param_dict['solar_mu']
    observe_attitude = solve_param_dict['observe_attitude']

    lambert_albedo=solve_param_dict['lambert_albedo']
    aerosol_humidity=solve_param_dict['aerosol_humidity']

    saved_name = ''
    saved_name += instrument + '_'
    saved_name += 'wl:'+str(wavelength)+'_'#allWavelengthsColor[wavelength]+'_'
    saved_name += 'od:'+str(cloud_target_cod)+'_'
    saved_name += 'al:'+str(cloud_altitude)+'_'
    saved_name += 'mu:'+str(solar_mu)+'_'
    saved_name += 'tp:'+str(cloud_type)+'_'
    saved_name += 'hu:'+str(aerosol_humidity)+'_'
    saved_name += 'la:'+str(lambert_albedo)+'_'
    saved_name += 'ol:'+str(observe_attitude)+'_'
    if cloud_type=='overcast':
        saved_name += 'ih:'+str(cloud_inhomogeneity)+'_'
    elif cloud_type=='broken':
        saved_name += 'cv:'+str(cloud_coverage)+'_'
    saved_name += "solver.nc"
    return saved_name
# cloud_type = 'overcast' #overcast指阴云，broken指破碎云
# cloud_inhomogeneity = 50 #只对于overcast有效
# cloud_coverage = 0.5 #只对于broken有效。调整该项时，可以只保持覆盖处的平均光学厚度不变