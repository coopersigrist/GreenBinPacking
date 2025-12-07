import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches


def f1(g,b):
    denom = 1+b*(1-g)

    if g <= 1/2:
        return (71/42+b*(1805/1806 - 71*g/42))/denom
    
    elif g <= 2/3:
        return (71/42+b*(451/903 - 29*g/42))/denom
    
    elif g <= 6/7:
        return (71/42+b*(50/301 - 8*g/42))/denom
    
    elif g < 42/43:
        return (71/42+b*(1/43 - g/42))/denom
    
    else:
        return (71/42)/denom  

def f2(g,b):
    return g*(1+b*(1-g))

def f3(g,b):
    return (1+2*g+3*b*g-2*b*g*g-b)/2

def f4(g,b):
    return 2/(1+b*(1-g))


# For Each G in [0.01, ... 0.99], B = 1.02...10
#   Find the lowest point of LB in range t in [1/gB^2, 1/B]
#      store in an array
# plot 2d image

def category():
    gs = (x * 0.001 for x in range(10,1000))
    results = []
    for g in gs:

        bs = (x * 0.01 for x in range(100,1000))
        bResults = []

        for b in bs:
            if g*b > 1:
                bResults.append(np.argmax([f1(g,b),f2(g,b),f3(g,b)])+1)
            else:
                bResults.append(0)

        results.append(bResults)


    fig, ax = plt.subplots(figsize = (8,4))
    # ax = fig.add_subplot()

    ys = np.linspace(0.01, .99, 990, True)
    xs = np.linspace(1, 9.9, 900, True)


    cmap = plt.cm.get_cmap('viridis', 4)
    bounds = np.arange(-0.5, 4, 1)
    norm = BoundaryNorm(bounds, cmap.N)
    # curveX = np.linspace(3.5,9.9,100)
    # curveY = 3.42/curveX
    # pc = ax.pcolormesh(xs, ys, results)
    image = ax.imshow(results, cmap=cmap, norm=norm, origin='lower')
    # ax.plot(curveX, curveY, color = "red")
    ax.set_xlabel("B")
    ax.set_yticks([0,200,400,600,800,990])
    ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])

    ax.set_xticks([0,225,450,675,900])
    ax.set_xticklabels(["1", "3", "5", "7", "9"])
    ax.set_ylabel("G")

    legend_handles = []
    n_functions = 4
    for i in range(n_functions):
        # Get the color corresponding to the current ID (i) from the colormap
        color = cmap(norm(i))
        # Create a colored patch (a square) for this function
        patch = mpatches.Patch(color=color, label=["NA","SmallBound","Dust","Mix"][i])
        legend_handles.append(patch)

    # 2. Display the legend using the created handles and the function names as labels
    # The labels are already set on the patch objects, so we just pass the handles.
    ax.legend(
        title= "Competitive Ratio",
        handles=legend_handles,
        loc='upper left',
        fontsize='10',
        bbox_to_anchor=(1.01, 1), # Place the legend outside the plot
    )

    plt.show()

            
def smooth():
    gs = np.linspace(0.01, .99, 990, True)
    results = []
    for g in gs:

        bs  = np.linspace(1, 9.9, 900, True)
        bResults = []

        for b in bs:
            if g*b > 1:
                bResults.append(max([f1(g,b),f2(g,b),f3(g,b)]))
            else:
                bResults.append(0)

        results.append(bResults)

    print(len(results[0]))

    fig, ax = plt.subplots(figsize = (8,4))
    # ax = fig.add_subplot()

    ys = np.linspace(0.01, .99, 990, True)
    xs = np.linspace(1, 9.9, 900, True)


    # curveX = np.linspace(3.5,9.9,100)
    # curveY = 3.42/curveX
    # pc = ax.pcolormesh(xs, ys, results)
    pc = ax.pcolormesh(xs, ys, results, shading='auto')
    # ax.plot(curveX, curveY, color = "red")
    ax.set_xlabel("B")
    # ax.set_yticks([0,200,400,600,800,990])
    # ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])

    # ax.set_xticks([0,225,450,675,900])
    # ax.set_xticklabels(["1", "3", "5", "7", "9"])
    ax.set_ylabel("G")
    fig.colorbar(pc)
    plt.show()

category()

            


