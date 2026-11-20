from functools import cache
from pathlib import Path
from zipfile import Path as ArchivePath

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter
import matplotlib.patches as patches


@cache
def _archive():
    return ArchivePath(Path(__file__).resolve().with_suffix(".zip"))


def _data_path(filename):
    return _archive().joinpath(str(filename))


def _loadtxt(filename, **kwargs):
    with _data_path(filename).open("rb") as stream:
        return np.loadtxt(stream, **kwargs)


def _open_data(filename, mode="r"):
    return _data_path(filename).open(mode, encoding="utf-8")


def DG_bc_barchart_resort(p_ungrouped_file, p_grouped_file):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)


    with _open_data(p_ungrouped_file, 'r') as f:
        p_ungrouped = np.array([float(line.strip()) for line in f.readlines()])

    with _open_data(p_grouped_file, 'r') as f:
        p_grouped = np.array([float(line.strip()) for line in f.readlines()])

    ungrouped_color = '#F1BFB577'
    grouped_color = '#788AB6'
    ungrouped_edgecolor = '#ED3B0E77'
    grouped_edgecolor = '#5B679B'


    positive_indices = np.where(p_grouped >= 0)[0]
    negative_indices = np.where(p_grouped < 0)[0]


    sorted_pos_indices = positive_indices[np.argsort(p_grouped[positive_indices])]
    sorted_neg_indices = negative_indices[np.argsort(p_grouped[negative_indices])]


    sorted_indices = np.concatenate((sorted_pos_indices, sorted_neg_indices))


    p_ungrouped_sorted = p_ungrouped[sorted_indices]
    p_grouped_sorted = p_grouped[sorted_indices]


    bar_width = 0.99
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))

    plt.bar(np.arange(len(p_grouped_sorted)), p_grouped_sorted, width=bar_width, label=r'$\overline{{M}}=\bar{d}$',
            color=grouped_color, alpha=0.4, edgecolor=grouped_edgecolor)
    plt.bar(np.arange(len(p_ungrouped_sorted)), p_ungrouped_sorted, width=bar_width, label=r'$\overline{{M}}=1.0$',
            color=ungrouped_color, edgecolor=ungrouped_edgecolor)


    plt.xlabel('Graph', fontsize = 14)
    plt.ylabel(r'$(b/c)^{\ast}$', fontsize = 14)
    plt.title(r'$\mu = 0.1$', fontsize = 14)

    plt.xticks([0, 29, 59, 89, 111], ['1', '30', '60', '90','112'])
    plt.axvline(x=60.5, color='gray', linestyle='--', linewidth=0.8)
    plt.yscale('symlog', linthresh=10)


    plt.legend(fontsize = 12)
    plt.xlim(-0.5, 111.5)
    plt.ylim(-7e2,7e2)


def UG_pq_barchart(p_ungrouped_file, p_grouped_file, q_ungrouped_file, q_grouped_file):

    with _open_data(p_ungrouped_file, 'r') as f:
        p_ungrouped = np.array([float(line.strip()) for line in f.readlines()])

    with _open_data(p_grouped_file, 'r') as f:
        p_grouped = np.array([float(line.strip()) for line in f.readlines()])

    with _open_data(q_ungrouped_file, 'r') as f:
        q_ungrouped = np.array([float(line.strip()) for line in f.readlines()])

    with _open_data(q_grouped_file, 'r') as f:
        q_grouped = np.array([float(line.strip()) for line in f.readlines()])


    ungrouped_color = '#F1BFB577'
    grouped_color = '#788AB6'
    ungrouped_edgecolor = '#ED3B0E77'
    grouped_edgecolor = '#5B679B'


    sorted_indices = np.argsort(p_ungrouped)
    p_ungrouped_sorted = p_ungrouped[sorted_indices]
    p_grouped_sorted = p_grouped[sorted_indices]
    q_ungrouped_sorted = q_ungrouped[sorted_indices]
    q_grouped_sorted = q_grouped[sorted_indices]


    bar_width = 0.99


    plt.figure(figsize=(5.2/1.6, 2.5/1.6))
    plt.bar(np.arange(len(p_grouped_sorted)), p_grouped_sorted, width=bar_width, label=r'$\overline{{M}}=\bar{d}$',
            color=grouped_color, alpha=0.4, edgecolor=grouped_edgecolor)
    plt.bar(np.arange(len(p_ungrouped_sorted)), p_ungrouped_sorted, width=bar_width, label=r'$\overline{{M}}=1.0$',
            color=ungrouped_color, edgecolor=ungrouped_edgecolor)


    plt.xlabel('Graph', fontsize = 14)
    plt.ylabel(r'$\langle p \rangle$', fontsize = 14)
    plt.title(r'$\delta = 0.001, \mu = 0.1$', fontsize = 14)
    plt.xlim(-0.5, 111.5)


    plt.xticks([0, 29, 59, 89, 111], ['1', '30', '60', '90','112'])


    plt.ylim(0.4983 , 0.501)
    plt.gca().yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    plt.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))


    plt.figure(figsize=(5.2/1.6, 2.5/1.6))
    plt.bar(np.arange(len(q_grouped_sorted)), q_grouped_sorted, width=bar_width, label=r'$\overline{{M}}=\bar{d}$',
            color=grouped_color, alpha=0.4, edgecolor=grouped_edgecolor)
    plt.bar(np.arange(len(q_ungrouped_sorted)), q_ungrouped_sorted, width=bar_width, label=r'$\overline{{M}}=1.0$',
            color=ungrouped_color, edgecolor=ungrouped_edgecolor)


    plt.xlabel('Graph', fontsize = 14)
    plt.ylabel(r'$\langle q \rangle$', fontsize = 14)
    plt.title(r'$\delta = 0.001, \mu = 0.1$', fontsize = 14)
    plt.xlim(-0.5, 111.5)
    plt.ylim(0.497, 0.500)
    plt.yticks([0.497, 0.498, 0.4990, 0.5])


    plt.xticks([0, 29, 59, 89, 111], ['1', '30', '60', '90','112'])

    plt.gca().yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    plt.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))


def TG_pq_barchart(p_ungrouped_file, p_grouped_file, q_ungrouped_file, q_grouped_file):

    with _open_data(p_ungrouped_file, 'r') as f:
        p_ungrouped = np.array([float(line.strip()) for line in f.readlines()])

    with _open_data(p_grouped_file, 'r') as f:
        p_grouped = np.array([float(line.strip()) for line in f.readlines()])

    with _open_data(q_ungrouped_file, 'r') as f:
        q_ungrouped = np.array([float(line.strip()) for line in f.readlines()])

    with _open_data(q_grouped_file, 'r') as f:
        q_grouped = np.array([float(line.strip()) for line in f.readlines()])

    ungrouped_color = '#F1BFB577'
    grouped_color = '#788AB6'
    ungrouped_edgecolor = '#ED3B0E77'
    grouped_edgecolor = '#5B679B'


    sorted_indices = np.argsort(p_ungrouped)
    p_ungrouped_sorted = p_ungrouped[sorted_indices]
    p_grouped_sorted = p_grouped[sorted_indices]
    q_ungrouped_sorted = q_ungrouped[sorted_indices]
    q_grouped_sorted = q_grouped[sorted_indices]


    bar_width = 0.99


    plt.figure(figsize=(5.2/1.6, 2.5/1.6))
    plt.bar(np.arange(len(p_grouped_sorted)), p_grouped_sorted, width=bar_width, label=r'$\overline{{M}}=\bar{d}$',
            color=grouped_color, alpha=0.4, edgecolor=grouped_edgecolor)
    plt.bar(np.arange(len(p_ungrouped_sorted)), p_ungrouped_sorted, width=bar_width, label=r'$\overline{{M}}=1.0$',
            color=ungrouped_color, edgecolor=ungrouped_edgecolor)


    plt.xlabel('Graph', fontsize = 14)
    plt.ylabel(r'$\langle p \rangle$', fontsize = 14)
    plt.title(r'$\delta = 0.001, \mu = 0.1$', fontsize = 14)
    plt.xlim(-0.5, 111.5)


    plt.xticks([0, 29, 59, 89, 111], ['1', '30', '60', '90','112'])


    plt.ylim(0.4972, 0.5)
    plt.yticks([0.498, 0.499, 0.50])
    plt.gca().yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    plt.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))


    plt.figure(figsize=(5.2/1.6, 2.5/1.6))
    plt.bar(np.arange(len(q_grouped_sorted)), q_grouped_sorted, width=bar_width, label=r'$\overline{{M}}=\bar{d}$',
            color=grouped_color, alpha=0.4, edgecolor=grouped_edgecolor)
    plt.bar(np.arange(len(q_ungrouped_sorted)), q_ungrouped_sorted, width=bar_width, label=r'$\overline{{M}}=1.0$',
            color=ungrouped_color, edgecolor=ungrouped_edgecolor)


    plt.xlabel('Graph', fontsize = 14)
    plt.ylabel(r'$\langle r \rangle$', fontsize = 14)
    plt.title(r'$\delta = 0.001, \mu = 0.1$', fontsize = 14)
    plt.xlim(-0.5, 111.5)
    plt.ylim(0.493, 0.499)

    plt.yticks([0.493, 0.495, 0.497, 0.499])


    plt.xticks([0, 29, 59, 89, 111], ['1', '30', '60', '90','112'])

    plt.gca().yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    plt.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))


def SHG_bc_barchart_resort(p_ungrouped_file, p_grouped_file):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)


    with _open_data(p_ungrouped_file, 'r') as f:
        p_ungrouped = np.array([float(line.strip()) for line in f.readlines()])

    with _open_data(p_grouped_file, 'r') as f:
        p_grouped = np.array([float(line.strip()) for line in f.readlines()])

    ungrouped_color = '#F1BFB577'
    grouped_color = '#788AB6'
    ungrouped_edgecolor = '#ED3B0E77'
    grouped_edgecolor = '#5B679B'


    positive_indices = np.where(p_ungrouped >= 0)[0]
    negative_indices = np.where(p_ungrouped < 0)[0]


    sorted_pos_indices = positive_indices[np.argsort(p_ungrouped[positive_indices])]
    sorted_neg_indices = negative_indices[np.argsort(p_ungrouped[negative_indices])]


    sorted_indices = np.concatenate((sorted_pos_indices, sorted_neg_indices))


    p_ungrouped_sorted = p_ungrouped[sorted_indices]
    p_grouped_sorted = p_grouped[sorted_indices]


    bar_width = 0.99
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))


    plt.bar(np.arange(len(p_grouped_sorted)), p_grouped_sorted, width=bar_width, label=r'$\overline{{M}}=\bar{d}$',
            color=grouped_color, alpha=0.4, edgecolor=grouped_edgecolor)
    plt.bar(np.arange(len(p_ungrouped_sorted)), p_ungrouped_sorted, width=bar_width, label=r'$\overline{{M}}=1.0$',
            color=ungrouped_color, edgecolor=ungrouped_edgecolor)


    plt.xlabel('Graph', fontsize = 14)
    plt.ylabel(r'$\langle h  \rangle$', fontsize = 14)
    plt.title(r'$\mu = 0.1$', fontsize = 14)


    plt.xticks([0, 29, 59, 89, 111], ['1', '30', '60', '90','112'])


    plt.ylim(0.498, 0.5)
    plt.yticks([0.498, 0.499, 0.50])
    plt.gca().yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    plt.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))


    plt.legend(fontsize = 12)
    plt.xlim(-0.5, 111.5)


def GEG_pq_barchart(p_ungrouped_file, p_grouped_file, q_ungrouped_file, q_grouped_file):

    with _open_data(p_ungrouped_file, 'r') as f:
        p_ungrouped = np.array([float(line.strip()) for line in f.readlines()])

    with _open_data(p_grouped_file, 'r') as f:
        p_grouped = np.array([float(line.strip()) for line in f.readlines()])

    with _open_data(q_ungrouped_file, 'r') as f:
        q_ungrouped = np.array([float(line.strip()) for line in f.readlines()])

    with _open_data(q_grouped_file, 'r') as f:
        q_grouped = np.array([float(line.strip()) for line in f.readlines()])

    ungrouped_color = '#F1BFB577'
    grouped_color = '#788AB6'
    ungrouped_edgecolor = '#ED3B0E77'
    grouped_edgecolor = '#5B679B'


    sorted_indices = np.argsort(p_ungrouped)
    p_ungrouped_sorted = p_ungrouped[sorted_indices]
    p_grouped_sorted = p_grouped[sorted_indices]
    q_ungrouped_sorted = q_ungrouped[sorted_indices]
    q_grouped_sorted = q_grouped[sorted_indices]


    bar_width = 0.99


    plt.figure(figsize=(5.2/1.6, 2.5/1.6))
    plt.bar(np.arange(len(p_grouped_sorted)), p_grouped_sorted, width=bar_width, label=r'$\overline{{M}}=\bar{d}$',
            color=grouped_color, alpha=0.4, edgecolor=grouped_edgecolor)
    plt.bar(np.arange(len(p_ungrouped_sorted)), p_ungrouped_sorted, width=bar_width, label=r'$\overline{{M}}=1.0$',
            color=ungrouped_color, edgecolor=ungrouped_edgecolor)


    plt.xlabel('Graph', fontsize = 14)
    plt.ylabel(r'$\langle \varphi \rangle$', fontsize = 14)
    plt.title(r'$\delta = 0.001, \mu = 0.1$', fontsize = 14)
    plt.xlim(-0.5, 111.5)

    plt.xticks([0, 29, 59, 89, 111], ['1', '30', '60', '90','112'])

    plt.ylim(0.498, 0.5)
    plt.yticks([0.498, 0.499, 0.50])
    plt.gca().yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    plt.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))


    plt.figure(figsize=(5.2/1.6, 2.5/1.6))
    plt.bar(np.arange(len(q_grouped_sorted)), q_grouped_sorted, width=bar_width, label=r'$\overline{{M}}=\bar{d}$',
            color=grouped_color, alpha=0.4, edgecolor=grouped_edgecolor)
    plt.bar(np.arange(len(q_ungrouped_sorted)), q_ungrouped_sorted, width=bar_width, label=r'$\overline{{M}}=1.0$',
            color=ungrouped_color, edgecolor=ungrouped_edgecolor)


    plt.xlabel('Graph', fontsize = 14)
    plt.ylabel(r'$\langle \omega \rangle$', fontsize = 14)
    plt.title(r'$\delta = 0.001, \mu = 0.1$', fontsize = 14)
    plt.xlim(-0.5, 111.5)

    plt.ylim(0.498, 0.5)


    plt.xticks([0, 29, 59, 89, 111], ['1', '30', '60', '90','112'])

    plt.gca().yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    plt.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))


def DTG_bc_barchart_resort(p_ungrouped_file, p_grouped_file):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)


    with _open_data(p_ungrouped_file, 'r') as f:
        p_ungrouped = np.array([float(line.strip()) for line in f.readlines()])

    with _open_data(p_grouped_file, 'r') as f:
        p_grouped = np.array([float(line.strip()) for line in f.readlines()])

    ungrouped_color = '#F1BFB577'
    grouped_color = '#788AB6'
    ungrouped_edgecolor = '#ED3B0E77'
    grouped_edgecolor = '#5B679B'


    positive_indices = np.where(p_ungrouped >= 0)[0]
    negative_indices = np.where(p_ungrouped < 0)[0]


    sorted_pos_indices = positive_indices[np.argsort(p_ungrouped[positive_indices])]
    sorted_neg_indices = negative_indices[np.argsort(p_ungrouped[negative_indices])]


    sorted_indices = np.concatenate((sorted_pos_indices, sorted_neg_indices))


    p_ungrouped_sorted = p_ungrouped[sorted_indices]
    p_grouped_sorted = p_grouped[sorted_indices]


    bar_width = 0.99
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))


    plt.bar(np.arange(len(p_grouped_sorted)), p_grouped_sorted, width=bar_width, label=r'$\overline{{M}}=\bar{d}$',
            color=grouped_color, alpha=0.4, edgecolor=grouped_edgecolor)
    plt.bar(np.arange(len(p_ungrouped_sorted)), p_ungrouped_sorted, width=bar_width, label=r'$\overline{{M}}=1.0$',
            color=ungrouped_color, edgecolor=ungrouped_edgecolor)


    plt.xlabel('Graph', fontsize = 14)
    plt.ylabel(r'$\langle p  \rangle$', fontsize = 14)
    plt.title(r'$\mu = 0.1$', fontsize = 14)

    plt.xticks([0, 29, 59, 89, 111], ['1', '30', '60', '90','112'])

    plt.axvline(x=60.5, color='gray', linestyle='--', linewidth=0.8)

    plt.ylim(0.498, 0.5)
    plt.yticks([0.498, 0.499, 0.50])
    plt.gca().yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    plt.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))


    plt.legend(fontsize = 12)
    plt.xlim(-0.5, 111.5)


def trustGame_pr_frequency_continual(lambda1, lambda2, lambda3, selection_intensity, b):
    p = 1/2 + selection_intensity * ( lambda1 * 1/12 * (b-1)     - lambda2 * 1/12 + lambda3 * (b-2)/24)
    r = 1/2 + selection_intensity * ( lambda2 * (-b/12)  - lambda3*(b/24) )
    return p,r


def ultimatumGame_pq_frequency_continual(lambda1, lambda2, lambda3, selection_intensity):
    p = 1/2 + selection_intensity * ( lambda1*1/12     - lambda2*1/12)
    q = 1/2 + selection_intensity * ( lambda1*(-1/12)  - lambda3*(1/24) )
    return p,q


def GEG_pew_frequency_continual(lambda1, lambda2, lambda3, selection_intensity, b):
    phi = 1/2 + selection_intensity * (- lambda2 * 1/6 - lambda3 * 1/12)
    omega = 1/2 + selection_intensity * ((b-1)/12 *lambda1 - lambda2 * (b+1)/12 - lambda3 * 1/12 )
    return phi,omega


def dictatorGame_pew_frequency_continual(lambda1, lambda2, lambda3, selection_intensity):
    p = 1/2 + selection_intensity * (- lambda2 * 1/6 - lambda3 * 1/12)
    return p


def DG_u_bc_bigdata_line(index, M, degree):

    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    plt.figure(figsize=(3.25, 3.25))


    gamma_1_positive_data = {'positive': [], 'm_values': []}
    gamma_1_negative_data = {'negative': [], 'm_values': []}
    gamma_minus_1_positive_data = {'positive': [], 'm_values': []}
    gamma_minus_1_negative_data = {'negative': [], 'm_values': []}
    gamma_0_positive_data = {'positive': [], 'm_values': []}
    gamma_0_negative_data = {'negative': [], 'm_values': []}


    for idx in range(1, 2):

        filenameSF1 = f'data_paneld/DonationGame_SF_BD_bcCritical_50_gamma1.0_degree{degree}_{idx}_u_variation.txt'
        try:
            data_matrixSF = _loadtxt(filenameSF1)
            rows = data_matrixSF[np.isclose(data_matrixSF[:, 2], M)]
            for m_value in np.unique(rows[:, 1]):
                m_rows = rows[rows[:, 1] == m_value]
                positive_values = m_rows[m_rows[:, 5] >= 0, 5]
                negative_values = m_rows[m_rows[:, 5] < 0, 5]
                if len(positive_values) > 0:
                    gamma_1_positive_data['positive'].append(np.mean(positive_values))
                    gamma_1_positive_data['m_values'].append(m_value)
                if len(negative_values) > 0:
                    gamma_1_negative_data['negative'].append(np.mean(negative_values))
                    gamma_1_negative_data['m_values'].append(m_value)
        except OSError:
            continue


        filenameSF2 = f'data_paneld/DonationGame_SF_BD_bcCritical_50_M50_degree{degree}_{idx}_u_variation.txt'
        try:
            data_matrixSF = _loadtxt(filenameSF2)
            rows = data_matrixSF[np.isclose(data_matrixSF[:, 2], 50)]
            for m_value in np.unique(rows[:, 1]):
                m_rows = rows[rows[:, 1] == m_value]
                positive_values = m_rows[m_rows[:, 5] >= 0, 5]
                negative_values = m_rows[m_rows[:, 5] < 0, 5]
                if len(positive_values) > 0:
                    gamma_minus_1_positive_data['positive'].append(np.mean(positive_values))
                    gamma_minus_1_positive_data['m_values'].append(m_value)
                if len(negative_values) > 0:
                    gamma_minus_1_negative_data['negative'].append(np.mean(negative_values))
                    gamma_minus_1_negative_data['m_values'].append(m_value)
        except OSError:
            continue


        filenameSF3 = f'data_paneld/DonationGame_SF_BD_bcCritical_50_gamma0.0_degree{degree}_{idx}_u_variation.txt'
        try:
            data_matrixSF = _loadtxt(filenameSF3)
            rows = data_matrixSF[np.isclose(data_matrixSF[:, 2], M)]
            for m_value in np.unique(rows[:, 1]):
                m_rows = rows[rows[:, 1] == m_value]
                positive_values = m_rows[m_rows[:, 5] >= 0, 5]
                negative_values = m_rows[m_rows[:, 5] < 0, 5]
                if len(positive_values) > 0:
                    gamma_0_positive_data['positive'].append(np.mean(positive_values))
                    gamma_0_positive_data['m_values'].append(m_value)
                if len(negative_values) > 0:
                    gamma_0_negative_data['negative'].append(np.mean(negative_values))
                    gamma_0_negative_data['m_values'].append(m_value)
        except OSError:
            continue

    def safe_plot(data, label, color):

        positive_values = data.get('positive', [])
        negative_values = data.get('negative', [])

        if len(data['m_values']) > 0:
            if len(positive_values) > 0:
                plt.plot(data['m_values'], positive_values, color=color,  linestyle='-', alpha=1, linewidth=2.0)
            if len(negative_values) > 0:
                plt.plot(data['m_values'], negative_values, color=color,  linestyle='-', alpha=1, label=label, linewidth=2.0)

    def plot_vertical_lines(positive_data, negative_data, color):

        if len(positive_data) > 0 and len(negative_data) > 0:
            max_positive_x = max(positive_data['m_values'])
            min_negative_x = min(negative_data['m_values'])
            vertical_x = (max_positive_x + min_negative_x) / 2
            plt.axvline(x=vertical_x, color=color, linestyle='--', linewidth = 1.5)


    def safe_plot_vertical_lines(data, label, color, negative_data=None):
        if len(data['m_values']) > 0:
            if negative_data and len(negative_data['m_values']) > 0:
                plot_vertical_lines(data, negative_data, color)


    safe_plot(gamma_minus_1_positive_data, 'Ungrouped', '#458c6e')
    safe_plot(gamma_minus_1_negative_data, r'$M = 1.0$', '#458c6e')
    safe_plot_vertical_lines(gamma_minus_1_positive_data, 'Ungrouped', '#458c6e',gamma_minus_1_negative_data)

    safe_plot(gamma_1_positive_data, r'$\gamma = 1.0$', '#0070bb')
    safe_plot(gamma_1_negative_data, r'$\gamma = 1.0$', '#0070bb')
    safe_plot_vertical_lines(gamma_1_positive_data, 'Ungrouped', '#0070bb', gamma_1_negative_data)


    safe_plot(gamma_0_positive_data, r'$\gamma = 0.0$', '#c1272c')
    safe_plot(gamma_0_negative_data, r'$\gamma = 0.0$', '#c1272c')
    safe_plot_vertical_lines(gamma_0_positive_data, 'Ungrouped','#c1272c', gamma_0_negative_data)

    rect1 = patches.Rectangle((0.0011,1e1), 0.01-0.0011, 1e2-1e1, linewidth=1.5, edgecolor='black', facecolor='none', linestyle='-')

    plt.gca().add_patch(rect1)


    plt.xlabel(r'Mutation rate, $\mu$', fontsize=14)
    plt.ylabel(r'$(b/c)^{\ast}$', fontsize=14)
    plt.title(rf'$\bar{{d}} = {degree} , M = {M}$', fontsize=14)
    plt.legend(loc='lower right', markerscale=0.01, frameon=True, fontsize = 11)
    plt.xlim(1e-3, 1)
    plt.xscale('log')
    plt.ylim(-3e3, 3e3)
    plt.axhline(y=0, color='grey', linestyle='--', linewidth = 1.5)
    plt.yscale('symlog', linthresh=10)


def DG_u_bc_bigdata_line_subfigure(index, M, degree):

    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    plt.figure(figsize=(1.3, 1.3))


    gamma_1_positive_data = {'positive': [], 'm_values': []}
    gamma_1_negative_data = {'negative': [], 'm_values': []}
    gamma_minus_1_positive_data = {'positive': [], 'm_values': []}
    gamma_minus_1_negative_data = {'negative': [], 'm_values': []}
    gamma_0_positive_data = {'positive': [], 'm_values': []}
    gamma_0_negative_data = {'negative': [], 'm_values': []}


    for idx in range(1, 2):

        filenameSF1 = f'data_paneld/DonationGame_SF_BD_bcCritical_50_gamma1.0_degree{degree}_{idx}_u_variation.txt'
        try:
            data_matrixSF = _loadtxt(filenameSF1)
            rows = data_matrixSF[np.isclose(data_matrixSF[:, 2], M)]
            for m_value in np.unique(rows[:, 1]):
                m_rows = rows[rows[:, 1] == m_value]
                positive_values = m_rows[m_rows[:, 5] >= 0, 5]
                negative_values = m_rows[m_rows[:, 5] < 0, 5]
                if len(positive_values) > 0:
                    gamma_1_positive_data['positive'].append(np.mean(positive_values))
                    gamma_1_positive_data['m_values'].append(m_value)
                if len(negative_values) > 0:
                    gamma_1_negative_data['negative'].append(np.mean(negative_values))
                    gamma_1_negative_data['m_values'].append(m_value)
        except OSError:
            continue


        filenameSF2 = f'data_paneld/DonationGame_SF_BD_bcCritical_50_M50_degree{degree}_{idx}_u_variation.txt'
        try:
            data_matrixSF = _loadtxt(filenameSF2)
            rows = data_matrixSF[np.isclose(data_matrixSF[:, 2], 50)]
            for m_value in np.unique(rows[:, 1]):
                m_rows = rows[rows[:, 1] == m_value]
                positive_values = m_rows[m_rows[:, 5] >= 0, 5]
                negative_values = m_rows[m_rows[:, 5] < 0, 5]
                if len(positive_values) > 0:
                    gamma_minus_1_positive_data['positive'].append(np.mean(positive_values))
                    gamma_minus_1_positive_data['m_values'].append(m_value)
                if len(negative_values) > 0:
                    gamma_minus_1_negative_data['negative'].append(np.mean(negative_values))
                    gamma_minus_1_negative_data['m_values'].append(m_value)
        except OSError:
            continue


        filenameSF3 = f'data_paneld/DonationGame_SF_BD_bcCritical_50_gamma0.0_degree{degree}_{idx}_u_variation.txt'
        try:
            data_matrixSF = _loadtxt(filenameSF3)
            rows = data_matrixSF[np.isclose(data_matrixSF[:, 2], M)]
            for m_value in np.unique(rows[:, 1]):
                m_rows = rows[rows[:, 1] == m_value]
                positive_values = m_rows[m_rows[:, 5] >= 0, 5]
                negative_values = m_rows[m_rows[:, 5] < 0, 5]
                if len(positive_values) > 0:
                    gamma_0_positive_data['positive'].append(np.mean(positive_values))
                    gamma_0_positive_data['m_values'].append(m_value)
                if len(negative_values) > 0:
                    gamma_0_negative_data['negative'].append(np.mean(negative_values))
                    gamma_0_negative_data['m_values'].append(m_value)
        except OSError:
            continue

    def safe_plot(data, label, color):

        positive_values = data.get('positive', [])
        negative_values = data.get('negative', [])

        if len(data['m_values']) > 0:
            if len(positive_values) > 0:
                plt.plot(data['m_values'], positive_values, color=color,  linestyle='-', alpha=1, linewidth=2.0)
            if len(negative_values) > 0:
                plt.plot(data['m_values'], negative_values, color=color,  linestyle='-', alpha=1, label=label, linewidth=2.0)

    def plot_vertical_lines(positive_data, negative_data, color):

        if len(positive_data) > 0 and len(negative_data) > 0:
            max_positive_x = max(positive_data['m_values'])
            min_negative_x = min(negative_data['m_values'])
            vertical_x = (max_positive_x + min_negative_x) / 2
            plt.axvline(x=vertical_x, color=color, linestyle='--', linewidth = 1.5)


    def safe_plot_vertical_lines(data, label, color, negative_data=None):
        if len(data['m_values']) > 0:
            if negative_data and len(negative_data['m_values']) > 0:
                plot_vertical_lines(data, negative_data, color)


    safe_plot(gamma_minus_1_positive_data, 'Ungrouped', '#458c6e')
    safe_plot(gamma_minus_1_negative_data, r'$M = N$', '#458c6e')
    safe_plot_vertical_lines(gamma_minus_1_positive_data, 'Ungrouped', '#458c6e',gamma_minus_1_negative_data)

    safe_plot(gamma_1_positive_data, r'$\gamma = 1.0$', '#0070bb')
    safe_plot(gamma_1_negative_data, r'$\gamma = 1.0$', '#0070bb')
    safe_plot_vertical_lines(gamma_1_positive_data, 'Ungrouped', '#0070bb', gamma_1_negative_data)


    safe_plot(gamma_0_positive_data, r'$\gamma = 0.0$', '#c1272c')
    safe_plot(gamma_0_negative_data, r'$\gamma = 0.0$', '#c1272c')
    safe_plot_vertical_lines(gamma_0_positive_data, 'Ungrouped','#c1272c', gamma_0_negative_data)

    rect1 = patches.Rectangle((0.00101,1e1), 0.01-0.00101, 1e2-1e1, linewidth=1.5, edgecolor='black', facecolor='none', linestyle='-')


    plt.xlim(0.001, 0.01)
    plt.xscale('log')
    plt.ylim(24, 41)
    plt.yticks([25, 40])


def TG_pq_vs_u_for_degrees(file_pattern, deg_values, M_numbers, b, selection_intensity=0.001):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    plt.figure(figsize=(3.25, 3.25))

    colors = ['#c1272c',  '#0070bb']

    for i, M_number in enumerate(M_numbers):
        for deg in deg_values:
            file_name = file_pattern.format(deg=deg, M_number=M_number)

            data = _loadtxt(file_name)
            u_values, lambda1_values, lambda2_values, lambda3_values = data.T


            p_values = []
            r_values = []
            for l1, l2, l3 in zip(lambda1_values, lambda2_values, lambda3_values):
                p, r = trustGame_pr_frequency_continual(l1, l2, l3, selection_intensity,b)
                p_values.append(p)
                r_values.append(r)


            plt.plot(u_values, p_values, linewidth=1.8 , label=rf'$\overline{{M}}=${M_number/30:.2f}, $\langle p \rangle$', color=colors[i], linestyle='-')
            plt.plot(u_values, r_values, linewidth=1.8 , label=rf'$\overline{{M}}=${M_number/30:.2f}, $\langle r \rangle$', color=colors[i], linestyle='--')


    plt.xscale('log')
    plt.xlim(1e-3,1)
    if deg_values[0] >=16:
        plt.xlabel(r'Mutation rate, $\mu$', fontsize = 13.5)
    if deg_values[0] in [4,10,16]:
        plt.ylabel('Mean value', fontsize = 13.5)


    plt.yticks([0.488, 0.492, 0.496, 0.5])

    plt.gca().yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    plt.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))

    plt.title(fr'$\bar{{d}} = {deg}$', fontsize = 13.5)
    plt.legend(loc='lower right', fontsize = 11)


def UG_pq_vs_u_for_degrees(file_pattern, deg_values, M_numbers, selection_intensity=0.001):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    plt.figure(figsize=(3.25, 3.25))
    colors = ['#c1272c',  '#0070bb']

    for i, M_number in enumerate(M_numbers):
        for deg in deg_values:
            file_name = file_pattern.format(deg=deg, M_number=M_number)

            data = _loadtxt(file_name)
            u_values, lambda1_values, lambda2_values, lambda3_values = data.T


            p_values = []
            q_values = []
            for l1, l2, l3 in zip(lambda1_values, lambda2_values, lambda3_values):
                p, q = ultimatumGame_pq_frequency_continual(l1, l2, l3, selection_intensity)
                p_values.append(p)
                q_values.append(q)


            plt.plot(u_values, p_values, linewidth=1.8 , label=rf'$\overline{{M}}=${M_number/30:.2f}, $\langle p \rangle$', color=colors[i], linestyle='-')
            plt.plot(u_values, q_values, linewidth=1.8 , label=rf'$\overline{{M}}=${M_number/30:.2f}, $\langle q \rangle$', color=colors[i], linestyle='--')


    plt.xlim(1e-3,1)
    plt.xscale('log')
    if deg_values[0] >=16:
        plt.xlabel(r'Mutation rate, $\mu$', fontsize = 13.5)
    if deg_values[0] in [4,10,16]:
        plt.ylabel('Mean value', fontsize = 13.5)


    plt.gca().yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    plt.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))


    plt.title(fr'$\bar{{d}} = {deg}$', fontsize = 13.5)
    plt.legend(loc='lower right', fontsize = 11)


def GEG_pq_vs_u_for_degrees(file_pattern, deg_values, M_numbers, b, selection_intensity=0.001):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    plt.figure(figsize=(3.25, 3.25))

    colors = ['#c1272c',  '#0070bb']

    for i, M_number in enumerate(M_numbers):
        for deg in deg_values:
            file_name = file_pattern.format(deg=deg, M_number=M_number)

            data = _loadtxt(file_name)
            u_values, lambda1_values, lambda2_values, lambda3_values = data.T


            p_values = []
            r_values = []
            for l1, l2, l3 in zip(lambda1_values, lambda2_values, lambda3_values):
                p, r = GEG_pew_frequency_continual(l1, l2, l3, selection_intensity, b)
                p_values.append(p)
                r_values.append(r)


            plt.plot(u_values, p_values, linewidth=1.8 , label=rf'$\overline{{M}}=${M_number/30:.2f}, $\langle \varphi \rangle$', color=colors[i], linestyle='-')
            plt.plot(u_values, r_values, linewidth=1.8 , label=rf'$\overline{{M}}=${M_number/30:.2f}, $\langle \omega \rangle$', color=colors[i], linestyle='--')


    plt.xscale('log')
    plt.xlim(1e-3,1)
    if deg_values[0] >=16:
        plt.xlabel(r'Mutation rate, $\mu$', fontsize = 13.5)
    if deg_values[0] in [4,10,16]:
        plt.ylabel('Mean value', fontsize = 13.5)


    plt.ylim(0.479, 0.501)

    plt.gca().yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    plt.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))

    plt.title(fr'$\bar{{d}} = {deg}$', fontsize = 13.5)
    plt.legend(loc='lower right', fontsize = 11)


def DTG_pq_vs_u_for_degrees(file_pattern, deg_values, M_numbers, selection_intensity=0.001):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    plt.figure(figsize=(3.25, 3.25))
    colors = ['#c1272c',  '#0070bb']

    for i, M_number in enumerate(M_numbers):
        for deg in deg_values:
            file_name = file_pattern.format(deg=deg, M_number=M_number)

            data = _loadtxt(file_name)
            u_values, lambda1_values, lambda2_values, lambda3_values = data.T


            p_values = []
            for l1, l2, l3 in zip(lambda1_values, lambda2_values, lambda3_values):
                p = dictatorGame_pew_frequency_continual(l1, l2, l3, selection_intensity)
                p_values.append(p)


            plt.plot(u_values, p_values, linewidth=1.8 , label=rf'$\overline{{M}}=${M_number/30:.2f}, $\langle p \rangle$', color=colors[i], linestyle='-')


    plt.xlim(1e-3,1)
    plt.xscale('log')
    if deg_values[0] >=16:
        plt.xlabel(r'Mutation rate, $\mu$', fontsize = 13.5)
    if deg_values[0] in [4,10,16]:
        plt.ylabel('Mean value', fontsize = 13.5)

    plt.yticks([0.485, 0.490, 0.495, 0.5])
    plt.gca().yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    plt.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))


    plt.title(fr'$\bar{{d}} = {deg}$', fontsize = 13.5)
    plt.legend(loc='lower right', fontsize = 11)


def SHG_pq_vs_u_for_degrees(degree, selection_intensity=0.001):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    plt.figure(figsize=(3.25, 3.25))
    colors = ['#458c6e', '#c1272c',  '#0070bb']


    file_name = f'data_paneld/DonationGame_SF_BD_bcCritical_50_M50_degree4_1_u_variation.txt'

    data = _loadtxt(file_name)
    gamma_values, u_values, M_values, K1_values, K2_values, bc_values = data.T

    R1 = (K1_values + K2_values)/4
    R2 = (K1_values - K2_values)/4

    sigma = 1.5
    b = 1.0

    p_values = 1/2 + selection_intensity /2 *b*( (sigma-1)*R1 -R2 )

    M_number = M_values[0]

    plt.plot(u_values, p_values, linewidth=1.8 , label=rf'$\overline{{M}}=${M_number/50:.2f}', color=colors[0], linestyle='-')

    for gamma in [0.0, 1.0]:
        file_name = f'data_paneld/DonationGame_SF_BD_bcCritical_50_gamma{gamma}_degree{degree}_1_u_variation.txt'

        data = _loadtxt(file_name)
        gamma_values, u_values, M_values, K1_values, K2_values, bc_values = data.T

        R1 = (K1_values + K2_values)/4
        R2 = (K1_values - K2_values)/4

        sigma = 1.5
        b = 1.0

        p_values = 1/2 + selection_intensity /2 *b*( (sigma-1)*R1 -R2 )

        M_number = M_values[0]

        plt.plot(u_values, p_values, linewidth=1.8 , label=rf'$\overline{{M}}=${M_number/50:.2f}, $\gamma = {gamma}$', color=colors[int(gamma+1)], linestyle='-')


    plt.xlim(1e-3,1)
    plt.xscale('log')


    plt.gca().yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    plt.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))


    plt.title(fr'$\bar{{d}} = {degree}$', fontsize = 13.5)
    plt.legend(loc='lower right', fontsize = 11)


def panel_a():
    DG_bc_barchart_resort('donationGame_networkOfSize6_bc_ungrouped_u0.1.txt', 'donationGame_networkOfSize6_bc_grouped_u0.1.txt')


def panel_b():
    TG_pq_barchart('trustGame_networkOfSize6_p_ungrouped_u0.1.txt', 'trustGame_networkOfSize6_p_grouped_u0.1.txt', 'trustGame_networkOfSize6_q_ungrouped_u0.1.txt', 'trustGame_networkOfSize6_q_grouped_u0.1.txt')


def panel_c():
    UG_pq_barchart('ultimatumGame_networkOfSize6_p_ungrouped_u0.1.txt', 'ultimatumGame_networkOfSize6_p_grouped_u0.1.txt', 'ultimatumGame_networkOfSize6_q_ungrouped_u0.1.txt', 'ultimatumGame_networkOfSize6_q_grouped_u0.1.txt')


def panel_d():
    SHG_bc_barchart_resort('SHG_networkOfSize6_bc_ungrouped_u0.1.txt', 'SHG_networkOfSize6_bc_grouped_u0.1.txt')


def panel_e():
    GEG_pq_barchart('GEG_networkOfSize6_p_ungrouped_u0.1.txt', 'GEG_networkOfSize6_p_grouped_u0.1.txt', 'GEG_networkOfSize6_q_ungrouped_u0.1.txt', 'GEG_networkOfSize6_q_grouped_u0.1.txt')


def panel_f():
    DTG_bc_barchart_resort('DTG_networkOfSize6_bc_ungrouped_u0.1.txt', 'DTG_networkOfSize6_bc_grouped_u0.1.txt')


def panel_g():
    DG_u_bc_bigdata_line(1, 100, 4)
    DG_u_bc_bigdata_line_subfigure(1, 100, 4)


def panel_h():
    TG_pq_vs_u_for_degrees("structure_coefficient_BD/MS_BD_SF_30_degree{deg}_1_M{M_number}_gamma1.0_structureCoefficient.txt", [4], [30, 50], b=1.5)


def panel_i():
    UG_pq_vs_u_for_degrees("structure_coefficient_BD/MS_BD_SF_30_degree{deg}_1_M{M_number}_gamma1.0_structureCoefficient.txt", [4], [30, 50])


def panel_j():
    SHG_pq_vs_u_for_degrees(4)


def panel_k():
    GEG_pq_vs_u_for_degrees("structure_coefficient_BD/MS_BD_SF_30_degree{deg}_1_M{M_number}_gamma1.0_structureCoefficient.txt", [4], [30, 50], b=5)


def panel_l():
    DTG_pq_vs_u_for_degrees("structure_coefficient_BD/MS_BD_SF_30_degree{deg}_1_M{M_number}_gamma1.0_structureCoefficient.txt", [4], [30, 50])


if __name__ == "__main__":
    output = Path("panels")
    output.mkdir(exist_ok=True)
    for plot in (panel_a, panel_b, panel_c, panel_d, panel_e, panel_f, panel_g, panel_h, panel_i, panel_j, panel_k, panel_l,):
        with plt.rc_context():
            plot()
            figures = plt.get_fignums()
            for number, figure in enumerate(figures, 1):
                suffix = f"_{number}" if len(figures) > 1 else ""
                plt.figure(figure).savefig(output / f"{plot.__name__}{suffix}.svg", bbox_inches="tight")
            plt.close("all")
