import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib as mpl
from sympy import Symbol, nsolve
import pickle
from algs import *
from scipy.stats import weibull_min
from plots_simulations import *

def read_from_file(filepath, n, skip=0, norm=1):
    with open(filepath, 'r') as f:
        numbers = []
        count = 0

        for line in f:
            if skip > 0:
                skip -= 1
                continue

            count+=1
            line = line.strip()
            numbers.append(float(line)/norm)

            if count > n:
                return numbers

    return numbers

weibull_dist_0 = weibull_min(c=2.5, loc=0, scale=50)
samples = weibull_dist_0.rvs(size=5000)
s2dot5 = [x/100 for x in samples if x<=100][0:3000]

weibull_dist_1 = weibull_min(c=3, loc=0, scale=50)
samples = weibull_dist_1.rvs(size=5000)
s3 = [x/100 for x in samples if x<=100][0:3000]

weibull_dist_2 = weibull_min(c=4, loc=0, scale=50)
samples = weibull_dist_2.rvs(size=5000)
s4 = [x/100 for x in samples if x<=100][0:3000]

weibull_dist_3 = weibull_min(c=5, loc=0, scale=50)
samples = weibull_dist_3.rvs(size=5000)
s5 = [x/100 for x in samples if x<=100][0:3000]

weibull_dist_4 = weibull_min(c=6, loc=0, scale=50)
samples = weibull_dist_4.rvs(size=5000)
s6 = [x/100 for x in samples if x<=100][0:3000]


### Compare Threshold with shape=2.5
# data0 = empirical_large( g = 0.5, bMax = 20, tnf_t= 0, ghar_t= 0, twf_t = 0, taaf_t= 0, smartOpt=True, plot=False, source="", data=s2dot5)
# data1 =  empirical_large( g = 0.5, bMax = 20, tnf_t= 1, ghar_t= 1, twf_t = 1, taaf_t= 0, smartOpt=True, plot=False, source="", data=s2dot5)
# data2 = empirical_large(g = 0.5, bMax = 20, tnf_t= 2, ghar_t= 2, twf_t = 2, taaf_t= 2, smartOpt=True, plot=False, source="", data=s2dot5)
# bs = 0.5*np.linspace(1.005/0.5,20/0.5, 30)
# with open("./Plots/Simulation/compare_threshold/unif.pickle", 'r') as f:
#     data = pickle.load(f)
# with open("./Plots/Supplement/weibull2dot5.pickle", 'wb') as f:
#     pickle.dump((data0,data1,data2), f)
# multiplot_compareThreshold((data0,data1,data2), bs, "multiplot_weibull2dot5.png", share_Y=True)


### Compare Threshold with shape=4
# data0 = empirical_large( g = 0.5, bMax = 20, tnf_t= 0, ghar_t= 0, twf_t = 0, taaf_t= 0, smartOpt=True, plot=False, source="", data=s4)
# data1 =  empirical_large( g = 0.5, bMax = 20, tnf_t= 1, ghar_t= 1, twf_t = 1, taaf_t= 0, smartOpt=True, plot=False, source="", data=s4)
# data2 = empirical_large(g = 0.5, bMax = 20, tnf_t= 2, ghar_t= 2, twf_t = 2, taaf_t= 2, smartOpt=True, plot=False, source="", data=s4)
# bs = 0.5*np.linspace(1.005/0.5,20/0.5, 30)
# # with open("./Plots/Simulation/compare_threshold/unif.pickle", 'r') as f:
# #     data = pickle.load(f)
# with open("./Plots/Supplement/weibull4.pickle", 'wb') as f:
#     pickle.dump((data0,data1,data2), f)
# multiplot_compareThreshold((data0,data1,data2), bs, "multiplot_weibull4.png", share_Y=True)

# ### Compare Threshold with shape=5
# data0 = empirical_large( g = 0.5, bMax = 20, tnf_t= 0, ghar_t= 0, twf_t = 0, taaf_t= 0, smartOpt=True, plot=False, source="", data=s5)
# data1 =  empirical_large( g = 0.5, bMax = 20, tnf_t= 1, ghar_t= 1, twf_t = 1, taaf_t= 0, smartOpt=True, plot=False, source="", data=s5)
# data2 = empirical_large(g = 0.5, bMax = 20, tnf_t= 2, ghar_t= 2, twf_t = 2, taaf_t= 2, smartOpt=True, plot=False, source="", data=s5)
# bs = 0.5*np.linspace(1.005/0.5,20/0.5, 30)
# # with open("./Plots/Simulation/compare_threshold/unif.pickle", 'r') as f:
# #     data = pickle.load(f)
# with open("./Plots/Supplement/weibull5.pickle", 'wb') as f:
#     pickle.dump((data0,data1,data2), f)
# multiplot_compareThreshold((data0,data1,data2), bs, "multiplot_weibull5.png", share_Y=True)

# ### Compare Threshold with shape=6
# data0 = empirical_large( g = 0.5, bMax = 20, tnf_t= 0, ghar_t= 0, twf_t = 0, taaf_t= 0, smartOpt=True, plot=False, source="", data=s6)
# data1 =  empirical_large( g = 0.5, bMax = 20, tnf_t= 1, ghar_t= 1, twf_t = 1, taaf_t= 0, smartOpt=True, plot=False, source="", data=s6)
# data2 = empirical_large(g = 0.5, bMax = 20, tnf_t= 2, ghar_t= 2, twf_t = 2, taaf_t= 2, smartOpt=True, plot=False, source="", data=s6)
# bs = 0.5*np.linspace(1.005/0.5,20/0.5, 30)
# # with open("./Plots/Simulation/compare_threshold/unif.pickle", 'r') as f:
# #     data = pickle.load(f)
# with open("./Plots/Supplement/weibull6.pickle", 'wb') as f:
#     pickle.dump((data0,data1,data2), f)
# multiplot_compareThreshold((data0,data1,data2), bs, "multiplot_weibull6.png", share_Y=True)


###Compare threshold [0.1,0.9]
# random1 = read_from_file("./Data/Randomly_Generated/BPP_1000_1000_0.1_0.8_1.txt",n=1000, skip=2, norm=1000)
# random2 = read_from_file("./Data/Randomly_Generated/BPP_1000_1000_0.1_0.8_2.txt",n=1000, skip=2, norm=1000)
# random3 = read_from_file("./Data/Randomly_Generated/BPP_1000_1000_0.1_0.8_3.txt",n=1000, skip=2, norm=1000)
# rand18 = [*random1, *random2, *random3]
rand19 = np.random.uniform(0.1, 0.9, 3000)
data0 = empirical_large( g = 0.5, bMax = 20, tnf_t= 0, ghar_t= 0, twf_t = 0, taaf_t= 0, smartOpt=True, plot=False, source="", data=rand19)
data1 =  empirical_large( g = 0.5, bMax = 20, tnf_t= 1, ghar_t= 1, twf_t = 1, taaf_t= 0, smartOpt=True, plot=False, source="", data=rand19)
data2 = empirical_large(g = 0.5, bMax = 20, tnf_t= 2, ghar_t= 2, twf_t = 2, taaf_t= 2, smartOpt=True, plot=False, source="", data=rand19)
bs = 0.5*np.linspace(1.005/0.5,20/0.5, 30)
# with open("./Plots/Simulation/compare_threshold/unif.pickle", 'r') as f:
#     data = pickle.load(f)
with open("./Plots/Supplement/random18.pickle", 'wb') as f:
    pickle.dump((data0,data1,data2), f)
multiplot_compareThreshold((data0,data1,data2), bs, "multiplot_random19_2.png", share_Y=True)

###Compare threshold [0.2,0.8]
# random1 = read_from_file("./Data/Randomly_Generated/BPP_1000_1000_0.2_0.7_1.txt",n=1000, skip=2, norm=1000)
# random2 = read_from_file("./Data/Randomly_Generated/BPP_1000_1000_0.2_0.7_2.txt",n=1000, skip=2, norm=1000)
# random3 = read_from_file("./Data/Randomly_Generated/BPP_1000_1000_0.2_0.7_3.txt",n=1000, skip=2, norm=1000)
# rand27 = [*random1, *random2, *random3]
rand28 = np.random.uniform(0.1, 0.9, 3000)
data0 = empirical_large( g = 0.5, bMax = 20, tnf_t= 0, ghar_t= 0, twf_t = 0, taaf_t= 0, smartOpt=True, plot=False, source="", data=rand28)
data1 =  empirical_large( g = 0.5, bMax = 20, tnf_t= 1, ghar_t= 1, twf_t = 1, taaf_t= 0, smartOpt=True, plot=False, source="", data=rand28)
data2 = empirical_large(g = 0.5, bMax = 20, tnf_t= 2, ghar_t= 2, twf_t = 2, taaf_t= 2, smartOpt=True, plot=False, source="", data=rand28)
bs = 0.5*np.linspace(1.005/0.5,20/0.5, 30)
# with open("./Plots/Simulation/compare_threshold/unif.pickle", 'r') as f:
#     data = pickle.load(f)
with open("./Plots/Supplement/random27.pickle", 'wb') as f:
    pickle.dump((data0,data1,data2), f)
multiplot_compareThreshold((data0,data1,data2), bs, "multiplot_random28_2.png", share_Y=True)

#data= read_from_file('./Data/Randomly_Generated/BPP_1000_100_0.2_0.8_3.txt',n=1000, skip=2)
# plt.hist(s0, bins=100, label="s0")
# plt.hist(s1, bins=100, label="s1")
# plt.hist(s2, bins=100, label="s2")
# plt.hist(s3, bins=100, label="s3")
# plt.hist(s4, bins=100, label="s4")
# plt.legend()
# plt.show()