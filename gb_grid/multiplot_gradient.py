import matplotlib.pyplot as plt
import numpy as np
import matplotlib.gridspec as gridspec
import math

def nf_1(g,b):
    return (2+b*(1-g))/(1+b*(1-g))

def nf_2(g,b):
    return (3*b*g-2+math.sqrt(5*b*b*g*g-8*b*g+4))/(b*g+math.sqrt(5*b*b*g*g-8*b*g+4))

def nf_3(g,b):
    return math.sqrt(b*g)

def nf_4(g,b):
    return (2*g+b*g*(1-g))/(2-g)

def nf_tau_tilde(g,b):
    return (2-b*g+math.sqrt(5*b*b*g*g-8*b*g+4))/(2*b*(b*g-1))

def NF_data(bs,gs):
    res = []
    for g in gs:
        bRes = []
        for b in bs:
            if g*b <= 1:
                bRes.append(nf_1(g,b))
            elif  g*b <= 2:
                if nf_tau_tilde(g,b) < 1-g:
                    bRes.append(nf_2(g,b))
                else:
                 bRes.append(nf_1(g,b))
            elif g*b <= 4:
                if math.sqrt(g/b) < 1-g:
                    bRes.append(nf_3(g,b))
                else:
                     bRes.append(nf_4(g,b))
            else:
                bRes.append(2)
        res.append(bRes)
    return res

def wf_1(g,b):
    bonus = 1-2*g if 1-2*g > 0 else 0
    return (2+b*bonus)/(1+b*(1-g))

def wf_2(g,b):
    return 2*b*g/(b*g+1)

def wf_3(g,b):
    return 2*g

def WF_data(bs,gs):
    res = []
    for g in gs:
        bRes = []
        for b in bs:
            if b*g < 1:
                bRes.append(wf_1(g,b))
            else:
                bRes.append(max(wf_2(g,b), wf_3(g,b)))

        res.append(bRes)
    return res

def aaf_2(g,b):
    return (6*g+1)/4

def aaf_3(g,b):
    return (1+2*g+3*b*g-2*b*g*g-b)/2

def aaf_4(g,b):
    return 2*g*b/(g*b+1)

def aaf_5(g,b):
    return (14*g*b+1)/(8*g*b+4)

def af_1(g,b):
    return (1.75+b*(1-7*g/4))/(1+b*(1-g))

def af_2(g,b):
    return (1.75+b*(0.5-3*g/4))/(1+b*(1-g))

def af_3(g,b):
    return (1.75)/(1+b*(1-g))


def AAF_data(bs,gs):
    res = []
    for g in gs:
        bRes = []
        for b in bs:
            if g*b > 1:
                if (1/b < 1-g):
                    if (b*g < 3.637):
                        bRes.append(aaf_4(g,b))
                    else:
                        bRes.append(aaf_5(g,b))
                elif (1/b >= 1-g):
                    if (1/(2*b) < 1-g):
                        if (b*g >= 3.637):
                            bRes.append(aaf_5(g,b))
                        else:
                            bRes.append(aaf_3(g,b))
                    else:
                        bRes.append(max([aaf_2(g,b),aaf_3(g,b)]))
            else:
                if g<= 1/2:
                    bRes.append(af_1(g,b))
                elif g<= 2/3:
                    bRes.append(af_2(g,b))
                else:
                    bRes.append(af_3(g,b))
        
        res.append(bRes)
    return res

def har1(g,b):
    return (71/42-71/42*b*g+b)/(1+b*(1-g))

def har2(g,b):
    return (71/42-29/42*b*g+b/2)/(1+b*(1-g))

def har3(g,b):
    return max([(71/42-b*(1-g)/6)/(1+b*(1-g)),(1.635833-b*(1-g)/2)/(1+b*(1-g)) ] )

def HAR_data(bs,gs):
    res = []
    for g in gs:
        bRes = []
        for b in bs:
            if g*b > 1:
                if (1/b < 1-g):
                    if (b*g < 3.637):
                        bRes.append(aaf_4(g,b))
                    else:
                        bRes.append(aaf_5(g,b))
                elif (1/b >= 1-g):
                    if (1/(2*b) < 1-g):
                        if (b*g >= 3.637):
                            bRes.append(aaf_5(g,b))
                        else:
                            bRes.append(aaf_3(g,b))
                    else:
                        bRes.append(max([aaf_2(g,b),aaf_3(g,b)]))
            else:
                if g<= 1/2:
                    bRes.append(har1(g,b))
                elif g<= 2/3:
                    bRes.append(har2(g,b))
                else:
                    bRes.append(har3(g,b))
        
        res.append(bRes)
    return res


def shared_colorbar():

    # --- 1. Generate Sample Data ---
    # Create 4 datasets with varying ranges but sharing a common scale.
    X = np.linspace(.01, 20, 1000) #Betas
    Y = np.linspace(0, 1, 1000, False) #G's
    # XX, YY = np.meshgrid(X, Y)

    Z1 = NF_data(X,Y)  
    Z2 = WF_data(X,Y)  
    Z3 = AAF_data(X,Y)                        
    Z4 = HAR_data(X,Y)  
    print(len(Z1[0]))      
    print(len(Z2[0]))  
    print(len(Z3[0]))  
    print(len(Z4[0]))      

    # --- 2. Setup Figure and Axes using Gridspec ---
    fig = plt.figure(figsize=(9, 6))

    # Define a GridSpec for 2 rows, 2 columns for the plots, 
    # and an extra column for the colorbar.
    gs = gridspec.GridSpec(2, 3, width_ratios=[1, 1, 0.08], wspace=0.3, hspace=0.3) 

    # Create the 4 main axes for the pcolormesh plots
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    axes = [ax1, ax2, ax3, ax4]

    # Create the dedicated axes for the colorbar (spanning 2 rows)
    cbar_ax = fig.add_subplot(gs[:, 2])

    # Define the common color limits (vmin/vmax) and colormap
    vmin = 1.0  # Common minimum value
    vmax = 2  # Common maximum value
    cmap = 'coolwarm'

    # --- 3. Plot pcolormesh and Link Colorbar ---
    # Plot the first pcolormesh and store the mappable object (pm1)
    # This object is needed to link the colorbar to the data.
    pm1 = ax1.pcolormesh(X, Y, Z1, vmin=vmin, vmax=vmax, cmap=cmap, shading='auto')

    # Plot the rest of the pcolormesh plots using the *same* vmin/vmax and cmap
    ax2.pcolormesh(X, Y, Z2, vmin=vmin, vmax=vmax, cmap=cmap, shading='auto')
    ax3.pcolormesh(X, Y, Z3, vmin=vmin, vmax=vmax, cmap=cmap, shading='auto')
    ax4.pcolormesh(X, Y, Z4, vmin=vmin, vmax=vmax, cmap=cmap, shading='auto')

    # --- 4. Create the Shared Colorbar ---
    # Create the colorbar using the first mappable object (pm1)
    # and specifying the dedicated colorbar axes (cbar_ax).
    cbar = fig.colorbar(pm1, cax=cbar_ax, orientation='vertical')
    cbar.set_label('Competitive Ratio')

    # --- 5. Final Touches ---
    # Add titles to the subplots
    titles = [r'$NextFit_{\tau^*}$', r'$WorstFit_{\tau^*}$', r'$AlmostAnyFit_{\tau^*}$', r'$Harmonic_{\tau^*}$']
    ax1.set_title(r'$NextFit_{\tau^*}$', fontsize=10)
    ax1.set_ylabel('G')

    ax2.set_title(r'$WorstFit_{\tau^*}$', fontsize=10)

    ax3.set_title(r'$AlmostAnyFit_{\tau^*}$', fontsize=10)
    ax3.set_xlabel(r'$\beta$')
    ax3.set_ylabel('G')

    ax4.set_title(r'$Harmonic_{\tau^*}$', fontsize=10)
    ax4.set_xlabel(r'$\beta$')


    # for ax, title in zip(axes, titles):
    #     ax.set_title(title, fontsize=10)
    #     ax.set_xlabel(r'$\beta$')
    #     ax.set_ylabel('G')

    # plt.suptitle('Best Comptetive Ratio Upper Bound', fontsize=14, y=1.00)
    plt.tight_layout(rect=[0, 0, 1, 0.98]) # Adjust layout for suptitle
    #. plt.show()
    plt.savefig(f"../Plots/CompetitiveRatio/allGB/multiplot_allGB_coolwarm.png", dpi=300)
    plt.clf()



def split_colorbar():

    # --- 1. Generate Sample Data ---
    # Create 4 datasets with varying ranges but sharing a common scale.
    X = np.linspace(.01, 20, 100) #Betas
    Y = np.linspace(0, 1, 100, False) #G's
    # XX, YY = np.meshgrid(X, Y)

    Z1 = NF_data(X,Y)  
    Z2 = WF_data(X,Y)  
    Z3 = AAF_data(X,Y)                        
    Z4 = HAR_data(X,Y)  
    print(len(Z1[0]))      
    print(len(Z2[0]))  
    print(len(Z3[0]))  
    print(len(Z4[0]))      

    # --- 2. Setup Figure and Axes using Gridspec ---
    fig = plt.figure(figsize=(9, 6))

    # Define a GridSpec for 2 rows, 2 columns for the plots, 
    # and an extra column for the colorbar.
    gs = gridspec.GridSpec(2, 2, width_ratios=[1, 1], wspace=0.3, hspace=0.3) 

    # Create the 4 main axes for the pcolormesh plots
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    axes = [ax1, ax2, ax3, ax4]

    # Create the dedicated axes for the colorbar (spanning 2 rows) 
    # cbar_ax = fig.add_subplot(gs[:, 2])

    # Define the common color limits (vmin/vmax) and colormap
    vmin = 1.0  # Common minimum value
    vmax = 2  # Common maximum value
    cmap = 'viridis'

    # --- 3. Plot pcolormesh and Link Colorbar ---
    # Plot the first pcolormesh and store the mappable object (pm1)
    # This object is needed to link the colorbar to the data.
    pm1 = ax1.pcolormesh(X, Y, Z1, vmin=vmin, vmax=vmax, cmap=cmap, shading='auto')
    # Plot the rest of the pcolormesh plots using the *same* vmin/vmax and cmap
    pm2 = ax2.pcolormesh(X, Y, Z2, vmin=vmin, vmax=vmax, cmap=cmap, shading='auto')
    pm3 = ax3.pcolormesh(X, Y, Z3, vmin=vmin, vmax=vmax, cmap=cmap, shading='auto')
    pm4 = ax4.pcolormesh(X, Y, Z4, vmin=vmin, vmax=vmax, cmap=cmap, shading='auto')

    # --- 4. Create the Shared Colorbar ---
    # Create the colorbar using the first mappable object (pm1)
    # and specifying the dedicated colorbar axes (cbar_ax).
    fig.colorbar(pm1, ax=ax1)
    fig.colorbar(pm2, ax=ax2)
    fig.colorbar(pm3, ax=ax3)
    fig.colorbar(pm4, ax=ax4)

    # --- 5. Final Touches ---
    # Add titles to the subplots
    titles = [r'$NextFit_{\tau^*}$', r'$WorstFit_{\tau^*}$', r'$AlmostAnyFit_{\tau^*}$', r'$Harmonic_{\tau^*}$']
    ax1.set_title(r'$NextFit_{\tau^*}$', fontsize=10)
    ax1.set_ylabel('G')

    ax2.set_title(r'$WorstFit_{\tau^*}$', fontsize=10)

    ax3.set_title(r'$AlmostAnyFit_{\tau^*}$', fontsize=10)
    ax3.set_xlabel(r'$\beta$')
    ax3.set_ylabel('G')

    ax4.set_title(r'$Harmonic_{\tau^*}$', fontsize=10)
    ax4.set_xlabel(r'$\beta$')

    # plt.suptitle('Best Comptetive Ratio Upper Bound', fontsize=14, y=1.00)
    plt.tight_layout(rect=[0, 0, 1, 0.98]) # Adjust layout for suptitle
    plt.show()

#split_colorbar()
shared_colorbar()
# print(har1(0.4,1))
# print(af_1(0.4,1))