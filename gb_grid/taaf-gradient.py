import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches



def f1(g,b):
    return 2/(1+b*(1-g)) #This LB is not valid for 1/B>1-G

def f2(g,b):
    return (6*g+1)/4
    # return (2-b*g+math.sqrt(5*(b*g)**2-8*b*g+4))/(2*b*(b*g-1))

def f3(g,b):
    return (1+2*g+3*b*g-2*b*g*g-b)/2

def taaf1(g,b):
    return 2*g*b/(g*b+1)

def taaf2(g,b):
    return (14*g*b+1)/(8*g*b+4)


def small1(g,b):
    return (1.75+b*(1-7*g/4))/(1+b*(1-g))

def small2(g,b):
    return (1.75+b*(0.5-3*g/4))/(1+b*(1-g))

def small3(g,b):
    return (1.75)/(1+b*(1-g))

# For Each G in [0.01, ... 0.99], B = 1.02...10
#   Find the lowest point of LB in range t in [1/gB^2, 1/B]
#      store in an array
# plot 2d image

gs = np.linspace(0.001,1, 1000, False)
results = []
for g in gs:

    bs = np.linspace(0.01,20, 1000, False)
    bResults = []

    for b in bs:
        if g*b > 1:
            if (1/b < 1-g):
                if (b*g < 3.637):
                    bResults.append(taaf1(g,b))
                else:
                    bResults.append(taaf2(g,b))
            elif (1/b >= 1-g):
                if (1/(2*b) < 1-g):
                    if (b*g >= 3.637):
                        bResults.append(taaf2(g,b))
                    else:
                        bResults.append(f3(g,b))
                else:
                    bResults.append(max([f2(g,b),f3(g,b)]))
        else:
            if g<= 1/2:
                bResults.append(small1(g,b))
            elif g<= 2/3:
                bResults.append(small2(g,b))
            else:
                bResults.append(small3(g,b))
            
    results.append(bResults)


fig, ax = plt.subplots(figsize = (8,4))
# ax = fig.add_subplot()

ys = np.linspace(0,1, 1000, False)
xs = np.linspace(0,20, 1000, False) #betas

curveX = np.linspace(0.5,.97,500,False)
curveY = (curveX-0.5)/(3*curveX-2*(curveX)**2-1)
pc = ax.pcolormesh(xs, ys, results, shading='auto')
# image = ax.imshow(results, cmap=cmap, norm=norm, origin='lower')
ax.plot(curveY, curveX, color = "red")
ax.set_xlabel("B")
# ax.set_yticks([0,200,400,600,800,990])
# ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])

# ax.set_xticks([0,2250,4500,6750,9000])
# ax.set_xticklabels(["0", "1", "2", "3", "4"])
ax.set_ylabel("G")
fig.colorbar(pc)


plt.show()

        


        


