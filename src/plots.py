import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter1d
from scipy.integrate import trapezoid
from scipy.stats import gaussian_kde
from scipy.stats import norm
import numpy as np

def normalize(y, x):
    area = trapezoid(y, x)
    return y / area

def draw_histogram(hists, x, sigma, show, filename):
    filename = filename.split('Histogram')[0] + '3in1/' + filename.split('../results/histograms/')[1]
    fig, ax = plt.subplots()
    fig.suptitle("Decision Time")
    for hist, color in zip(hists, ['blue', 'green', 'red']):
        ax.plot(x, gaussian_filter1d(hist/np.sum(hist), sigma=sigma), 0.005, color=color)
        ax.axvline(np.sum(hist*x)/np.sum(hist), color=color, linestyle='--')
        ax.text(np.sum(hist*x)/np.sum(hist), plt.ylim()[1]*1.05, f'{np.sum(hist*x)/np.sum(hist):.2f}', color=color, ha='center', va='top', rotation=45)
    ax.set_xlabel("Decision Time (ms)")
    ax.set_ylabel("% of trials")

    if(show):
        plt.show()
    else:
        plt.savefig(filename)

    plt.close(fig)

def draw_rates(rate1, rate2, rate3, eps, title, x_label, y_label1, y_label2, y_label3, show, filename):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 5))
    fig.suptitle(title)
    ax1.plot(eps, rate1)
    ax1.set_xlabel(x_label)
    ax1.set_ylabel(y_label1)

    ax2.plot(eps, rate2)
    ax2.set_xlabel(x_label)
    ax2.set_ylabel(y_label2)

    ax3.plot(eps, rate3)
    ax3.set_xlabel(x_label)
    ax3.set_ylabel(y_label3)

    if(show):
        plt.show()
    else:
        plt.savefig(filename)

    plt.close(fig)

def draw_histograms(hist1, hist2, hist3, x, show, filename):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 5))
    fig.suptitle("Decision Time")
    y_max = 0.005

    color = 'blue'
    ax1.plot(x, normalize(hist1, x), color=color)
    ax1.axvline(np.sum(hist1*x)/np.sum(hist1), color=color, linestyle='--')
    ax1.text(np.sum(hist1*x)/np.sum(hist1), y_max*0.9, f'{np.sum(hist1*x)/np.sum(hist1):.2f}', color=color, ha='center', va='top', rotation=0)
    ax1.set_ylim(0, y_max)
    ax1.set_title("Easy Tasks")
    ax1.set_xlabel("Decision time (ms)")
    ax1.set_ylabel("% of trials")

    color = 'green'
    ax2.plot(x, normalize(hist2, x), color=color)
    ax2.axvline(np.sum(hist2*x)/np.sum(hist2), color=color, linestyle='--')
    ax2.text(np.sum(hist2*x)/np.sum(hist2), y_max*0.9, f'{np.sum(hist2*x)/np.sum(hist2):.2f}', color=color, ha='center', va='top', rotation=0)
    ax2.set_ylim(0, y_max)
    ax2.set_title("Ambiguous Tasks")
    ax2.set_xlabel("Decision time (ms)")
    ax2.set_ylabel("% of trials")

    color = 'red'
    ax3.plot(x, normalize(hist3, x), color=color)
    ax3.axvline(np.sum(hist3*x)/np.sum(hist3), color=color, linestyle='--')
    ax3.text(np.sum(hist3*x)/np.sum(hist3), y_max*0.9, f'{np.sum(hist3*x)/np.sum(hist3):.2f}', color=color, ha='center', va='top', rotation=0)
    ax3.set_ylim(0, y_max)
    ax3.set_title("Misleading Tasks")
    ax3.set_xlabel("Decision time (ms)")
    ax3.set_ylabel("% of trials")
    if(show):
        plt.show()
    else:
        plt.savefig(filename)

    plt.close(fig)

def draw_histograms_error(hist1, hist2, hist3, err1, err2, err3, x, show, filename):
    filename = filename.split('Histogram')[0] + 'hist_errors/' + filename.split('../results/histograms/')[1]
    fig, ((ax1, ax2, ax3),(ax4, ax5, ax6)) = plt.subplots(2, 3, figsize=(20, 10))
    fig.suptitle("Decision Time")
    fig.subplots_adjust(hspace=0.3, wspace=0.25)
    y_max = 0.005

    color = 'blue'
    ax1.plot(x, normalize(hist1, x), color=color)
    ax1.axvline(np.sum(hist1*x)/np.sum(hist1), color=color, linestyle='--')
    ax1.text(np.sum(hist1*x)/np.sum(hist1), y_max*0.9, f'{np.sum(hist1*x)/np.sum(hist1):.2f}', color=color, ha='center', va='top', rotation=0)
    ax1.set_ylim(0, y_max)
    ax1.set_title("Easy Tasks")
    ax1.set_xlabel("Decision time (ms)")
    ax1.set_ylabel("% of trials")

    color = 'green'
    ax2.plot(x, normalize(hist2, x), color=color)
    ax2.axvline(np.sum(hist2*x)/np.sum(hist2), color=color, linestyle='--')
    ax2.text(np.sum(hist2*x)/np.sum(hist2), y_max*0.9, f'{np.sum(hist2*x)/np.sum(hist2):.2f}', color=color, ha='center', va='top', rotation=0)
    ax2.set_ylim(0, y_max)
    ax2.set_title("Ambiguous Tasks")
    ax2.set_xlabel("Decision time (ms)")
    ax2.set_ylabel("% of trials")

    color = 'red'
    ax3.plot(x, normalize(hist3, x), color=color)
    ax3.axvline(np.sum(hist3*x)/np.sum(hist3), color=color, linestyle='--')
    ax3.text(np.sum(hist3*x)/np.sum(hist3), y_max*0.9, f'{np.sum(hist3*x)/np.sum(hist3):.2f}', color=color, ha='center', va='top', rotation=0)
    ax3.set_ylim(0, y_max)
    ax3.set_title("Misleading Tasks")
    ax3.set_xlabel("Decision time (ms)")
    ax3.set_ylabel("% of trials")

    color = 'blue'
    ax4.plot(x, np.divide(err1, hist1, out=np.zeros_like(err1, dtype=float), where=hist1 != 0), 1, color=color)
    ax4.set_title("Easy Tasks")
    ax4.set_xlabel("Decision time (ms)")
    ax4.set_ylabel("% of errors")

    color = 'green'
    ax5.plot(x, np.divide(err2, hist2, out=np.zeros_like(err2, dtype=float), where=hist2 != 0), 1, color=color)
    ax5.set_title("Ambiguous Tasks")
    ax5.set_xlabel("Decision time (ms)")
    ax5.set_ylabel("% of errors")

    color = 'red'
    ax6.plot(x, np.divide(err3, hist3, out=np.zeros_like(err3, dtype=float), where=hist3 != 0), 1, color=color)
    ax6.set_title("Misleading Tasks")
    ax6.set_xlabel("Decision time (ms)")
    ax6.set_ylabel("% of errors")

    if(show):
        plt.show()
    else:
        plt.savefig(filename)

    plt.close(fig)

def draw_histograms_error_smooth(hist1, hist2, hist3, err1, err2, err3, x, show, filename):    
    sigma = 10
    filename = filename.split('Histogram')[0]  + 'hist_errors/sigma' + str(sigma)  + filename.split('../results/histograms/')[1]
    fig, ((ax1, ax2, ax3),(ax4, ax5, ax6)) = plt.subplots(2, 3, figsize=(20, 10))
    fig.suptitle("Decision Time")
    fig.subplots_adjust(hspace=0.3, wspace=0.25)
    y_max = 0.005

    color = 'blue'
    ax1.plot(x, gaussian_filter1d(normalize(hist1, x), sigma=sigma), color=color)
    ax1.axvline(np.sum(hist1*x)/np.sum(hist1), color=color, linestyle='--')
    ax1.text(np.sum(hist1*x)/np.sum(hist1), y_max*0.9, f'{np.sum(hist1*x)/np.sum(hist1):.2f}', color=color, ha='center', va='top', rotation=0)
    ax1.set_ylim(0, y_max)
    ax1.set_title("Easy Tasks")
    ax1.set_xlabel("Decision time (ms)")
    ax1.set_ylabel("% of trials")

    color = 'green'
    ax2.plot(x, gaussian_filter1d(normalize(hist2, x), sigma=sigma), color=color)
    ax2.axvline(np.sum(hist2*x)/np.sum(hist2), color=color, linestyle='--')
    ax2.text(np.sum(hist2*x)/np.sum(hist2), y_max*0.9, f'{np.sum(hist2*x)/np.sum(hist2):.2f}', color=color, ha='center', va='top', rotation=0)
    ax2.set_ylim(0, y_max)
    ax2.set_title("Ambiguous Tasks")
    ax2.set_xlabel("Decision time (ms)")
    ax2.set_ylabel("% of trials")

    color = 'red'
    ax3.plot(x, gaussian_filter1d(normalize(hist1, x), sigma=sigma), color=color)
    ax3.axvline(np.sum(hist3*x)/np.sum(hist3), color=color, linestyle='--')
    ax3.text(np.sum(hist3*x)/np.sum(hist3), y_max*0.9, f'{np.sum(hist3*x)/np.sum(hist3):.2f}', color=color, ha='center', va='top', rotation=0)
    ax3.set_ylim(0, y_max)
    ax3.set_title("Misleading Tasks")
    ax3.set_xlabel("Decision time (ms)")
    ax3.set_ylabel("% of trials")

    color = 'blue'
    ax4.plot(x, gaussian_filter1d(np.divide(err1, hist1, out=np.zeros_like(err1, dtype=float), where=hist1 != 0), sigma=sigma), 1, color=color)
    ax4.set_title("Easy Tasks")
    ax4.set_xlabel("Decision time (ms)")
    ax4.set_ylabel("% of errors")

    color = 'green'
    ax5.plot(x, gaussian_filter1d(np.divide(err2, hist2, out=np.zeros_like(err2, dtype=float), where=hist2 != 0), sigma=sigma), 1, color=color)
    ax5.set_title("Ambiguous Tasks")
    ax5.set_xlabel("Decision time (ms)")
    ax5.set_ylabel("% of errors")

    color = 'red'
    ax6.plot(x, gaussian_filter1d(np.divide(err3, hist3, out=np.zeros_like(err3, dtype=float), where=hist3 != 0), sigma=sigma), 1, color=color)
    ax6.set_title("Misleading Tasks")
    ax6.set_xlabel("Decision time (ms)")
    ax6.set_ylabel("% of errors")

    if(show):
        plt.show()
    else:
        plt.savefig(filename)

    plt.close(fig)

def draw_pdf_cdf(pdf, pred_pdf, cdf, pred_cdf, x, show = True, filename = ''):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle("Model Distribution")
    ax1.plot(x, pdf*100, color='blue', label='Real PDF')
    ax1.plot(x, pred_pdf*100, color='green', label='Pred PDF')
    ax1.set_title("Probability Density Function")
    ax1.set_xlabel("Decision time (ms)")
    ax1.set_ylabel("% of trials")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(x, cdf, color='blue', label='Real CDF')
    ax2.plot(x, pred_cdf, color='green', label='Pred CDF')
    ax2.set_title("Cumulative Distribution Function")
    ax2.set_xlabel("Decision time (ms)")
    ax2.set_ylabel("% of trials")
    ax2.legend()
    ax2.grid(True)
    
    if(show):
        plt.show()
    else:
        plt.savefig(filename)

    plt.close(fig)

def draw_im_matrix(matrix, r2, r1, r2_name, r1_name, title, bar_title, show, filename):
    fig, ax1 = plt.subplots()
    im = ax1.pcolormesh(r2, r1, matrix, shading='nearest', cmap='viridis')
    ax1.set_title(title)
    ax1.set_xlabel(r2_name)
    ax1.set_ylabel(r1_name)
    cbar = fig.colorbar(im, ax=ax1)
    cbar.ax.set_title(bar_title, fontsize=10, pad=8)

    fig.tight_layout()
    if(show):
        plt.show()
    else:
        plt.savefig(filename)

    plt.close(fig)

def draw_surface_matrix(matrix, r2, r1, r2_name, r1_name, title, bar_title, show, filename):
    fig = plt.figure(figsize=(7,7))
    ax1 = fig.add_subplot(111, projection='3d')
    R2, R1 = np.meshgrid(r2, r1)

    surf = ax1.plot_surface(R2, R1, matrix, cmap='plasma')
    ax1.set_title(title)
    ax1.set_xlabel(r2_name)
    ax1.set_ylabel(r1_name)
    cbar = fig.colorbar(surf, ax=ax1)
    cbar.ax.set_title(bar_title, fontsize=10, pad=8)
    ax1.view_init(elev=35, azim=-120)
    fig.tight_layout()
    if(show):
        plt.show()
    else:
        plt.savefig(filename)

    plt.close(fig)

def draw_cdf_pdf_array(mu_array, sigma_array, r1, r1_name, show, filename):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    x = np.linspace(0, 3600, 1000)
    cmap = plt.cm.viridis
    length = len(mu_array)
    for i in range(length):
        color = cmap(i/length)
        mu = mu_array[i]
        sigma = sigma_array[i]
        val = r1[i]
        cdf = norm.cdf(x, loc=mu, scale=sigma)
        pdf = norm.pdf(x, loc=mu, scale=sigma)
        ax1.plot(x, pdf*100, color=color, label=r1_name + '=' + str(val))
        ax2.plot(x, cdf, color=color, label=r1_name + '=' + str(val))

    ax1.set_title("Probability Density Function")
    ax1.set_xlabel("Decision time (ms)")
    ax1.set_ylabel("% of trials")
    ax1.legend()

    ax2.set_title("Cumulative Distribution Function")
    ax2.set_xlabel("Decision time (ms)")
    ax2.set_ylabel("% of trials")
    ax2.legend()


    if(show):
        plt.show()
    else:
        plt.savefig(filename)

    plt.close(fig)

def draw_pdf_cdf_from_dt(dt, show = True, filename = ''):
    label = ['All trials', 'Easy trials', 'Ambiguous trials','Misleading trials']
    color = ['black', 'blue', 'green', 'red']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    for i in range(len(dt)):
        x = np.linspace(min(dt[i]), max(dt[i]), 1000)
        cdf = np.searchsorted(np.sort(dt[i]), x, side="right") / len(dt[i])
        pdf = gaussian_kde(dt[i])(x)
        ax1.plot(x, pdf*100, color=color[i], label=label[i])
        ax2.plot(x, cdf, color=color[i], label=label[i])

    fig.suptitle("Model Distribution")
    ax1.set_title("Probability Density Function")
    ax1.set_xlabel("Decision time (ms)")
    ax1.set_ylabel("% of trials")
    ax1.grid(True)
    ax1.legend()
    ax2.set_title("Cumulative Distribution Function")
    ax2.set_xlabel("Decision time (ms)")
    ax2.set_ylabel("% of trials")
    ax2.grid(True)
    ax2.legend()
    
    if(show):
        plt.show()
    else:
        plt.savefig(filename)

    plt.close(fig)

def draw_im_and_cdf(matrix, r2, r1, r2_name, r1_name, global_min, global_max, point, min_value, mv_point, title, bar_title, dt, mu, sigma, color, label, show, filename):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(title)
    im = ax1.pcolormesh(r2, r1, matrix, shading='nearest', cmap='viridis', vmin=global_min, vmax=global_max)
    for i in range(len(mv_point)):
        ax1.axvline(point[i][0], color=color[i], linestyle='--', linewidth=1.5)
        ax1.axhline(point[i][1], color=color[i], linestyle='--', linewidth=1.5)
        ax1.text(mv_point[i][0], mv_point[i][1], str(round(min_value[i], 2)), color=color[i], fontsize=12, ha='center', va='center')
    ax1.set_title('Kolmogorov-Smirnov Distance')
    ax1.set_xlabel(r2_name)
    ax1.set_ylabel(r1_name)
    cbar = fig.colorbar(im, ax=ax1)
    cbar.ax.set_title(bar_title, fontsize=10, pad=8)

    for i in range(len(dt)):
        x = np.linspace(min(dt[i]), max(dt[i]), 1000)
        cdf = np.searchsorted(np.sort(dt[i]), x, side="right") / len(dt[i])
        pred_cdf = norm.cdf(x, loc=mu[i], scale=sigma[i])
        ax2.plot(x, cdf , color=color[i], label='Monkey CDF ' + label[i])
        ax2.plot(x, pred_cdf , color=color[i], linestyle='--', label='Model CDF ' + label[i])
    ax2.set_title("Cumulative Distribution Function")
    ax2.set_xlabel("Decision time (ms)")
    ax2.set_ylabel("% of trials")
    ax2.legend(fontsize=8)
    ax2.grid(True)

    fig.tight_layout()
    if(show):
        plt.show()
    else:
        plt.savefig(filename)

    plt.close(fig)

def draw_multiple_pdf_cdf(dt, x, title, label, mu, sigma, show, filename):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(title)
    colors = plt.cm.viridis(np.linspace(0, 1, 4))
    for i in range(len(dt)):
        cdf = np.searchsorted(np.sort(dt[i]), x[1], side="right") / len(dt[i])
        pdf = gaussian_kde(dt[i])(x[i])
        ax1.plot(x[i], pdf*100, color=colors[i], label=label[i])
        ax2.plot(x[1], cdf, color=colors[i], label=label[i])
    cdf = norm.cdf(x[1], loc=mu, scale=sigma)
    pdf = norm.pdf(x[1], loc=mu, scale=sigma)
    ax1.plot(x[1], pdf*100, color=colors[-1], label='Fitted normal (MWN)')
    ax2.plot(x[1], cdf, color=colors[-1], label='Fitted normal (MWN)')
    ax1.set_title("Probability Density Function")
    ax1.set_xlabel("Decision time (ms)")
    ax1.set_ylabel("% of trials")
    ax1.legend(fontsize=8)

    ax2.set_title("Cumulative Distribution Function")
    ax2.set_xlabel("Decision time (ms)")
    ax2.set_ylabel("% of trials")
    ax2.legend(fontsize=8)

    if(show):
        plt.show()
    else:
        plt.savefig(filename)

    plt.close(fig)

def draw_multiple_pdf_cdf_interpolation(dt, x, title, label, mu, sigma, mu_interp, sigma_interp, show, filename):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(title)
    colors = plt.cm.viridis(np.linspace(0, 1, 5))
    for i in range(len(dt)):
        cdf = np.searchsorted(np.sort(dt[i]), x[1], side="right") / len(dt[i])
        pdf = gaussian_kde(dt[i])(x[i])
        ax1.plot(x[i], pdf*100, color=colors[i], label=label[i])
        ax2.plot(x[1], cdf, color=colors[i], label=label[i])
    cdf = norm.cdf(x[1], loc=mu, scale=sigma)
    pdf = norm.pdf(x[1], loc=mu, scale=sigma)
    ax1.plot(x[1], pdf*100, color=colors[-2], label='Fitted normal (MWN)')
    ax2.plot(x[1], cdf, color=colors[-2], label='Fitted normal (MWN)')
    cdf = norm.cdf(x[1], loc=mu_interp, scale=sigma_interp)
    pdf = norm.pdf(x[1], loc=mu_interp, scale=sigma_interp)
    ax1.plot(x[1], pdf*100, color=colors[-1], label='Interpolated normal')
    ax2.plot(x[1], cdf, color=colors[-1], label='Interpolated normal')
    ax1.set_title("Probability Density Function")
    ax1.set_xlabel("Decision time (ms)")
    ax1.set_ylabel("% of trials")
    ax1.legend(fontsize=8)

    ax2.set_title("Cumulative Distribution Function")
    ax2.set_xlabel("Decision time (ms)")
    ax2.set_ylabel("% of trials")
    ax2.legend(fontsize=8)
    
    if(show):
        plt.show()
    else:
        plt.savefig(filename)

    plt.close(fig)

def draw_pdf_cdf_vs_monkey(pdf, cdf, m_pdf, m_cdf, x, title, label, show, filename):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(title)
    colors = ['blue', 'green', 'red']
    trial_class = [' (easy)', ' (ambiguous)', ' (misleading)']
    for i in range(len(pdf)):
        ax1.plot(x[0], pdf[i]*100, color=colors[i], label=label[0] + trial_class[i])
        ax1.plot(x[1], m_pdf[i]*100, color=colors[i], label=label[1] + trial_class[i], linestyle='--')
        ax2.plot(x[1], cdf[i], color=colors[i], label=label[0] + trial_class[i])
        ax2.plot(x[1], m_cdf[i], color=colors[i], label=label[1] + trial_class[i], linestyle='--')
    ax1.set_title("Probability Density Function")
    ax1.set_xlabel("Decision time (ms)")
    ax1.set_ylabel("% of trials")
    ax1.legend(fontsize=5)

    ax2.set_title("Cumulative Distribution Function")
    ax2.set_xlabel("Decision time (ms)")
    ax2.set_ylabel("% of trials")
    ax2.legend(fontsize=5)

    if(show):
        plt.show()
    else:
        plt.savefig(filename)

    plt.close(fig)

def draw_reward_rate_dt(rr_dt, dt_idx, sigma, title, show, filename):
    fig, (ax1) = plt.subplots(1, figsize=(8, 5))
    fig.suptitle(title)
    colors = ['red', 'blue']
    label = ['Best Model', 'Model']
    for i in range(len(rr_dt)):
        ax1.plot(dt_idx[i], gaussian_filter1d(rr_dt[i], sigma=sigma), color=colors[i], label=label[i])
    ax1.set_xlabel("Decision time (ms)")
    ax1.set_ylabel("Normalized Reward Rate")
    ax1.legend()

    if(show):
        plt.show()
    else:
        plt.savefig(filename)

    plt.close(fig)

def draw_reward_rate_ep(rr_l, ep_l, title, label, show, filename):
    fig, (ax1) = plt.subplots(1, figsize=(5, 5))
    fig.suptitle(title)
    colors = ['green', 'blue']
    for i in range(len(rr_l)):
        ax1.plot(ep_l, rr_l[i], color=colors[i], label=label[i])
    ax1.set_xlabel("Number of episodes")
    ax1.set_ylabel("Reward Rate")
    ax1.legend()

    if(show):
        plt.show()
    else:
        plt.savefig(filename)

    plt.close(fig)