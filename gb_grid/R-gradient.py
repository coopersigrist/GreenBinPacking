import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches



def f1(g,b):
    # return (b*g*(1-g)-1+g)/(1-b-b*g) # weight thing for TAAF
    return (1.5)/(1+b*(1-g))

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
            tmp = f1(g,b)
            if tmp > 1:
                bResults.append(f1(g,b))
            else:
                bResults.append(0)
        else:
            bResults.append(0)

    results.append(bResults)

fig, ax = plt.subplots(figsize = (8,4))
# ax = fig.add_subplot()

ys = np.linspace(0,1, 1000, False)
xs = np.linspace(0,20, 1000, False) #betas

curveX = np.linspace(0.6,.98,500,False)
curveY = (1)/(2*(1-curveX))
pc = ax.pcolormesh(xs, ys, results, shading='auto')
# image = ax.imshow(results, cmap=cmap, norm=norm, origin='lower'
ax.plot(curveY, curveX, color = "red")
ax.set_xlabel("B")
# ax.set_yticks([0,200,400,600,800,990])
# ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])

# ax.set_xticks([0,2250,4500,6750,9000])
# ax.set_xticklabels(["0", "1", "2", "3", "4"])
ax.set_ylabel("G")
fig.colorbar(pc)


plt.show()

        


        


