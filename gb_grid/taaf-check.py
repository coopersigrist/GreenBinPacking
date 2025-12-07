import numpy as np
import math
from matplotlib.pyplot import figure, show



def f1(g,b):
    return 2/(1+b*(1-g))

def f2(g,b):
    return (6*g+1)/4
    # return (2-b*g+math.sqrt(5*(b*g)**2-8*b*g+4))/(2*b*(b*g-1))

def f3(g,b):
    return (1+2*g+3*b*g-2*b*g*g-b)/2


# For Each G in [0.01, ... 0.99], B = 1.02...10
#   Find the lowest point of LB in range t in [1/gB^2, 1/B]
#      store in an array
# plot 2d image

gs = (x * 0.001 for x in range(10,1000))
results = []
for g in gs:

    bs = (x * 0.01 for x in range(100,1000))
    bResults = []

    for b in bs:
        if g*b > 1:
            if 1/b < 1-g:
                bResults.append(-1)
            else:
                bResults.append(np.argmax([f1(g,b),f2(g,b),f3(g,b)]))

        else:
            bResults.append(-2)

    results.append(bResults)


fig = figure()
ax = fig.add_subplot()

ys = np.linspace(0.01, .99, 990, True)
xs = np.linspace(1, 9.9, 900, True)

curveY = np.linspace(0.01,0.95,100)
curveX = 1/(2*(1-curveY))
pc = ax.pcolormesh(xs, ys, results)
ax.plot(curveX, curveY, color = "red")
ax.set_xlabel("B")
ax.set_ylabel("G")
fig.colorbar(pc)
show()

        


        


