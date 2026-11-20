from functools import cache
from pathlib import Path
from zipfile import Path as ArchivePath

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter


@cache
def _archive():
    return ArchivePath(Path(__file__).resolve().with_suffix(".zip"))


def _data_path(filename):
    return _archive().joinpath(str(filename))


def _loadtxt(filename, **kwargs):
    with _data_path(filename).open("rb") as stream:
        return np.loadtxt(stream, **kwargs)


def _trust_frequency(lambda1, lambda2, lambda3, selection_intensity, b):
    p = 1/2 + selection_intensity * ( lambda1 * 1/12 * (b-1)     - lambda2 * 1/12 + lambda3 * (b-2)/24)
    r = 1/2 + selection_intensity * ( lambda2 * (-b/12)  - lambda3*(b/24) )
    return p,r


def trust_vs_mutation_with_simulation(file_pattern, deg_values, M_numbers, b, gamma, selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))
    colors = ['#c1272c', '#4758A2', '#0070bb', '#c1272c']

    for i, M_number in enumerate(M_numbers):
        if (M_number == 40) or (M_number == 60):
            continue
        for deg in deg_values:
            file_name = file_pattern.format(deg=deg, M_number=M_number)
            data = _loadtxt(file_name)
            gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

            filtered_indices = np.where(gamma_values == gamma)
            u_values_filtered = u_values[filtered_indices]
            lambda1_filtered = lambda1_values[filtered_indices]
            lambda2_filtered = lambda2_values[filtered_indices]
            lambda3_filtered = lambda3_values[filtered_indices]

            p_values = []
            r_values = []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                p, r = _trust_frequency(l1, l2, l3, selection_intensity, b)
                p_values.append(p)
                r_values.append(r)

            plt.plot(u_values_filtered, p_values, linewidth=2.0, label=rf'M={M_number}, $\langle p \rangle$', color=colors[i], linestyle='-')
            plt.plot(u_values_filtered, r_values, linewidth=2.0, label=rf'M={M_number}, $\langle r \rangle$', color=colors[i], linestyle='--')

    ite = 50
    data30 = np.zeros((5,2))
    data50 = np.zeros((5,2))

    for index in range(1,ite+1):
        filename30 = f'EDF3_data/data_figure4_panel_a_M30_gamma1.0_selectionIntenstiy0.005_100000000times_{index}.txt'
        filename50 = f'EDF3_data/data_figure4_panel_a_M50_gamma1.0_selectionIntenstiy0.005_100000000times_{index}.txt'
        temp30 = _loadtxt(filename30)
        temp50 = _loadtxt(filename50)
        data30 += temp30
        data50 += temp50

    for index in range(1,6):
        filename30_ori = f'EDF3_data/data_figure4_panel_a_M30_gamma1.0_selectionIntenstiy0.005_1000000000times_{index}.txt'
        filename50_ori = f'EDF3_data/data_figure4_panel_a_M50_gamma1.0_selectionIntenstiy0.005_1000000000times_{index}.txt'
        temp30_ori = _loadtxt(filename30_ori)
        temp50_ori = _loadtxt(filename50_ori)
        data30 += temp30_ori
        data50 += temp50_ori

    data30 /= ite * 100000000 * 30 * 2
    data50 /= ite * 100000000 * 50 * 2

    u_set = [10**(-2.5), 10**(-2), 10**(-1.5), 10**(-1), 10**(-0.5)]
    plt.scatter(u_set, data30[:,0], marker='s', color=colors[0])
    plt.scatter(u_set, data30[:,1], marker='o', color=colors[0])
    plt.scatter(u_set, data50[:,0], marker='s', color=colors[2])
    plt.scatter(u_set, data50[:,1], marker='o', color=colors[2])

    ite_addition=10 + 10
    data30_addition = np.zeros((10,2))
    data50_addition = np.zeros((10,2))

    for index in range(1,ite_addition+1):
        filename30_addition = f'EDF3_data/data_figure4_panel_a_M30_gamma1.0_selectionIntenstiy0.005_500000000times_{index}.txt'
        filename50_addition = f'EDF3_data/data_figure4_panel_a_M50_gamma1.0_selectionIntenstiy0.005_500000000times_{index}.txt'

        temp30_addition = _loadtxt(filename30_addition)
        temp50_addition = _loadtxt(filename50_addition)

        data30_addition += temp30_addition
        data50_addition += temp50_addition

    data30_addition /= ite_addition * 500000000 * 30
    data50_addition /= ite_addition * 500000000 * 50

    u_set_addition = [10**(-2.5-0.5/3), 10**(-2.5+0.5/3), 10**(-2.5 + 1.0/3), 10**(-2+0.5/3), 10**(-2+1.0/3), 10**(-1.5+0.5/3), 10**(-1.5+1.0/3), 10**(-1+0.5/3), 10**(-1+1.0/3), 10**(-0.5+0.5/3)]
    plt.scatter(u_set_addition, data30_addition[:,0], marker='s', color=colors[0])
    plt.scatter(u_set_addition, data30_addition[:,1], marker='o', color=colors[0])
    plt.scatter(u_set_addition, data50_addition[:,0], marker='s', color=colors[2])
    plt.scatter(u_set_addition, data50_addition[:,1], marker='o', color=colors[2])

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

    plt.ylim(0.4735,0.5015)

    plt.xlim(1e-3, 1)

    plt.xscale('log')
    plt.xlabel(r'Mutation rate, $\mu$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$\gamma={gamma}$', fontsize = 14)
    plt.legend(loc='lower right')


def trust_vs_gamma_by_mutation(file_pattern, deg_values, M_numbers, b, mutation_rates,selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))

    colors = ['#c1272c', '#0070bb']

    M_number = M_numbers[0]
    for i, mutation_rate in enumerate(mutation_rates):
        for deg in deg_values:
            file_name = file_pattern.format(deg=deg, M_number=M_number)
            data = _loadtxt(file_name)
            gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

            filtered_indices = np.where(u_values == mutation_rate)
            gamma_values_filtered = gamma_values[filtered_indices]
            lambda1_filtered = lambda1_values[filtered_indices]
            lambda2_filtered = lambda2_values[filtered_indices]
            lambda3_filtered = lambda3_values[filtered_indices]

            phi_values = []
            omega_values = []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                phi,omega = _trust_frequency(l1, l2, l3, selection_intensity, b)
                phi_values.append(phi)
                omega_values.append(omega)

            plt.plot(gamma_values_filtered, phi_values, linewidth=2.0, label=rf'$\mu$={mutation_rate}, $\langle \varphi \rangle$', color=colors[i], linestyle='-')
            plt.plot(gamma_values_filtered, omega_values, linewidth=2.0, label=rf'$\mu$={mutation_rate}, $\langle \omega \rangle$', color=colors[i], linestyle='--')

            if M_number == 30:
                mean_phi_value = np.mean(phi_values)
                mean_omega_value = np.mean(omega_values)
                plt.axhline(mean_phi_value, color=colors[i], linestyle='-', linewidth=2.0)
                plt.axhline(mean_omega_value, color=colors[i], linestyle='--', linewidth=2.0)

    plt.xlim(-4,4)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

    plt.axvline(x=1, linewidth = 1.5, color='grey', linestyle='--')

    plt.xlabel(r'$\gamma$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$\overline{{M}}={M_number}$', fontsize = 14)
    plt.legend(fontsize = 12)


def trust_vs_mutation_by_network(deg, b, M_value, gamma, selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))

    colors = ['#c1272c', '#0070bb','orange','black']

    accumulated_p_RR = np.zeros(50)
    accumulated_p_SF = np.zeros(50)
    accumulated_r_RR = np.zeros(50)
    accumulated_r_SF = np.zeros(50)

    p_SF_all = []
    r_SF_all = []
    p_RR_all = []
    r_RR_all = []

    ite_number = 10
    for index in range(1, ite_number+1):
        file_name = f'EDF3_data/StructureCoefficient_RR_DB_30_degree{deg}_{index}_M{M_value}_u_variation.txt'
        data = _loadtxt(file_name)
        gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

        filtered_indices = np.where((gamma_values == 1.0))
        u_values_filtered = u_values[filtered_indices]
        lambda1_filtered = lambda1_values[filtered_indices]
        lambda2_filtered = lambda2_values[filtered_indices]
        lambda3_filtered = lambda3_values[filtered_indices]

        p_values, r_values = [], []
        for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
            p, r = _trust_frequency(l1, l2, l3, selection_intensity, b)
            p_values.append(p)
            r_values.append(r)

        accumulated_p_RR += p_values
        accumulated_r_RR += r_values

        p_RR_all.append(p_values)
        r_RR_all.append(r_values)

        file_name = f'EDF3_data/StructureCoefficient_SF_DB_30_degree{deg}_{index}_M{M_value}_u_variation.txt'
        data = _loadtxt(file_name)
        gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

        filtered_indices = np.where((gamma_values == gamma))
        u_values_filtered_SF = u_values[filtered_indices]
        lambda1_filtered = lambda1_values[filtered_indices]
        lambda2_filtered = lambda2_values[filtered_indices]
        lambda3_filtered = lambda3_values[filtered_indices]

        p_values_SF, r_values_SF = [], []
        for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
            p, r = _trust_frequency(l1, l2, l3, selection_intensity, b)
            p_values_SF.append(p)
            r_values_SF.append(r)

        accumulated_p_SF += p_values_SF
        accumulated_r_SF += r_values_SF

        p_SF_all.append(p_values_SF)
        r_SF_all.append(r_values_SF)

    accumulated_p_RR /= ite_number
    accumulated_p_SF /= ite_number
    accumulated_r_RR /= ite_number
    accumulated_r_SF /= ite_number

    p_SF_all = np.array(p_SF_all)
    r_SF_all = np.array(r_SF_all)
    p_RR_all = np.array(p_RR_all)
    r_RR_all = np.array(r_RR_all)

    error_margin_RR_p = np.std(p_RR_all, axis=0)
    error_margin_SF_p = np.std(p_SF_all, axis=0)
    error_margin_RR_r = np.std(r_RR_all, axis=0)
    error_margin_SF_r = np.std(r_SF_all, axis=0)

    plt.fill_between(u_values_filtered, accumulated_p_RR - error_margin_RR_p, accumulated_p_RR + error_margin_RR_p,
                     color=colors[1], alpha=0.2)
    plt.fill_between(u_values_filtered, accumulated_r_RR - error_margin_RR_r, accumulated_r_RR + error_margin_RR_r,
                     color=colors[1], alpha=0.2)

    plt.fill_between(u_values_filtered, accumulated_p_SF - error_margin_SF_p, accumulated_p_SF + error_margin_SF_p,
                     color=colors[0], alpha=0.2)
    plt.fill_between(u_values_filtered, accumulated_r_SF - error_margin_SF_r, accumulated_r_SF + error_margin_SF_r,
                     color=colors[0], alpha=0.2)

    plt.plot(u_values_filtered, accumulated_p_RR, label=rf'RR, $\langle p \rangle$', color=colors[1], linewidth=2.0)
    plt.plot(u_values_filtered, accumulated_r_RR, label=rf'RR, $\langle r \rangle$', color=colors[1], linewidth=2.0, linestyle='--')
    plt.plot(u_values_filtered, accumulated_p_SF, label=rf'BA, $\langle p \rangle$', color=colors[0], linewidth=2.0)
    plt.plot(u_values_filtered, accumulated_r_SF, label=rf'BA, $\langle r \rangle$', color=colors[0], linewidth=2.0, linestyle='--')

    plt.xlim(1e-3, 1)
    plt.xscale('log')

    plt.yticks([0.47, 0.48, 0.49, 0.50])
    plt.xlabel(r'Mutation rate, $\mu$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$\overline{{M}}={M_value}, \gamma={gamma}$')
    plt.legend(loc='best', fontsize = 12)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))


def trust_vs_gamma_by_network(file_pattern, deg_values, M_numbers, b, mutation_rates,selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))
    colors = ['#c1272c', '#0070bb']
    M_number = M_numbers[0]

    for i, mutation_rate in enumerate(mutation_rates):
        for deg in deg_values:
            file_name = file_pattern.format(deg=deg, M_number=M_number)
            data = _loadtxt(file_name)
            gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

            filtered_indices = np.where(u_values == mutation_rate)
            gamma_values_filtered = gamma_values[filtered_indices]
            lambda1_filtered = lambda1_values[filtered_indices]
            lambda2_filtered = lambda2_values[filtered_indices]
            lambda3_filtered = lambda3_values[filtered_indices]

            phi_values = []
            omega_values = []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                phi,omega = _trust_frequency(l1, l2, l3, selection_intensity, b)
                phi_values.append(phi)
                omega_values.append(omega)

            plt.plot(gamma_values_filtered, phi_values, linewidth=2.0, label=rf'SF, $\langle p \rangle$', color=colors[i], linestyle='-')
            plt.plot(gamma_values_filtered, omega_values, linewidth=2.0, label=rf'SF, $\langle r \rangle$', color=colors[i], linestyle='--')

    file_name = "EDF3_data/SC_RR_DB_30_degree4_1_M_variation.txt"
    data = _loadtxt(file_name)
    gamma_values, u_values, M_values, lambda1_values, lambda2_values, lambda3_values = data.T

    filtered_indices = np.where((u_values == mutation_rate) & (M_values == M_number))
    lambda1_filtered = lambda1_values[filtered_indices]
    lambda2_filtered = lambda2_values[filtered_indices]
    lambda3_filtered = lambda3_values[filtered_indices]

    phi_values = []
    omega_values = []
    for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
        phi,omega = _trust_frequency(l1, l2, l3, selection_intensity, b)
        phi_values.append(phi)
        omega_values.append(omega)

    phi_values = np.repeat(phi_values, len(gamma_values_filtered))
    omega_values = np.repeat(omega_values, len(gamma_values_filtered))

    plt.plot(gamma_values_filtered, phi_values, linewidth=2.0, label=rf'RR, $\langle p \rangle$', color=colors[1], linestyle='-')
    plt.plot(gamma_values_filtered, omega_values, linewidth=2.0, label=rf'RR, $\langle r \rangle$', color=colors[1], linestyle='--')

    plt.xlim(-4,4)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

    plt.axvline(x=1, linewidth = 1.5, color='grey', linestyle='--')

    plt.xlabel(r'$\gamma$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$\overline{{M}}={M_number}$', fontsize = 14)
    plt.legend(fontsize = 12)


def _ultimatum_frequency(lambda1, lambda2, lambda3, selection_intensity):
    p = 1/2 + selection_intensity * ( lambda1*1/12     - lambda2*1/12)
    q = 1/2 + selection_intensity * ( lambda1*(-1/12)  - lambda3*(1/24) )
    return p,q


def ultimatum_vs_mutation_with_simulation(file_pattern, deg_values, M_numbers, gamma, selection_intensity=0.001):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))
    colors = ['#c1272c', '#4758A2', '#0070bb', '#0070bb']

    for i, M_number in enumerate(M_numbers):
        if (M_number == 40) or (M_number == 60):
            continue
        for deg in deg_values:
            file_name = file_pattern.format(deg=deg, M_number=M_number)
            data = _loadtxt(file_name)
            gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

            filtered_indices = np.where(gamma_values == gamma)
            u_values_filtered = u_values[filtered_indices]
            lambda1_filtered = lambda1_values[filtered_indices]
            lambda2_filtered = lambda2_values[filtered_indices]
            lambda3_filtered = lambda3_values[filtered_indices]

            p_values = []
            q_values = []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                p, q = _ultimatum_frequency(l1, l2, l3, selection_intensity)
                p_values.append(p)
                q_values.append(q)

            plt.plot(u_values_filtered, p_values, linewidth=2.0, label=rf'M={M_number}, $\langle p \rangle$', color=colors[i], linestyle='-')
            plt.plot(u_values_filtered, q_values, linewidth=2.0, label=rf'M={M_number}, $\langle q \rangle$', color=colors[i], linestyle='--')

    ite = 50
    data30 = np.zeros((5,2))
    data50 = np.zeros((5,2))

    for index in range(1,ite+1):
        filename30 = f'EDF4_data/data_figure5_panel_a_M30_gamma1.0_selectionIntenstiy0.005_100000000times_{index}.txt'
        filename50 = f'EDF4_data/data_figure5_panel_a_M50_gamma1.0_selectionIntenstiy0.005_100000000times_{index}.txt'

        temp30 = _loadtxt(filename30)
        temp50 = _loadtxt(filename50)

        data30 += temp30
        data50 += temp50

    data30 /= ite * 100000000 * 30
    data50 /= ite * 100000000 * 50

    u_set = [10**(-2.5), 10**(-2), 10**(-1.5), 10**(-1), 10**(-0.5)]
    plt.scatter(u_set, data30[:,0], marker='s', color=colors[0])
    plt.scatter(u_set, data30[:,1], marker='o', color=colors[0])
    plt.scatter(u_set, data50[:,0], marker='s', color=colors[2])
    plt.scatter(u_set, data50[:,1], marker='o', color=colors[2])

    plt.xlim(1e-3,1)
    plt.ylim(0.468, 0.5125)
    plt.xscale('log')
    plt.xlabel(r'Mutation rate, $\mu$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$\bar{{d}} = {deg}, \gamma = {gamma}$', fontsize = 14)
    plt.legend(loc='upper right')

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))


def ultimatum_vs_gamma_by_mutation(file_pattern, deg_values, M_numbers, mutation_rates,selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))
    colors = ['#c1272c', '#0070bb']
    M_number = M_numbers[0]

    for i, mutation_rate in enumerate(mutation_rates):
        for deg in deg_values:
            file_name = file_pattern.format(deg=deg, M_number=M_number)
            data = _loadtxt(file_name)
            gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

            filtered_indices = np.where(u_values == mutation_rate)
            gamma_values_filtered = gamma_values[filtered_indices]
            lambda1_filtered = lambda1_values[filtered_indices]
            lambda2_filtered = lambda2_values[filtered_indices]
            lambda3_filtered = lambda3_values[filtered_indices]

            phi_values = []
            omega_values = []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                phi,omega =  _ultimatum_frequency(l1, l2, l3, selection_intensity)
                phi_values.append(phi)
                omega_values.append(omega)

            plt.plot(gamma_values_filtered, phi_values, linewidth=2.0, label=rf'$\mu$={mutation_rate}, $\langle p \rangle$', color=colors[i], linestyle='-')
            plt.plot(gamma_values_filtered, omega_values, linewidth=2.0, label=rf'$\mu$={mutation_rate}, $\langle q \rangle$', color=colors[i], linestyle='--')

            if M_number == 30:
                mean_phi_value = np.mean(phi_values)
                mean_omega_value = np.mean(omega_values)
                plt.axhline(mean_phi_value, color=colors[i], linestyle='-', linewidth=2.0)
                plt.axhline(mean_omega_value, color=colors[i], linestyle='--', linewidth=2.0)

    plt.xlim(-4,4)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

    plt.axvline(x=1, linewidth = 1.5, color='grey', linestyle='--')


    plt.xlabel(r'$\gamma$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$\overline{{M}}={M_number}$', fontsize = 14)
    plt.legend(fontsize = 12)


def ultimatum_vs_mutation_by_network(deg, M_value, gamma, selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))

    colors = ['#c1272c', '#0070bb','orange','black']

    accumulated_p_RR = np.zeros(50)
    accumulated_p_SF = np.zeros(50)
    accumulated_r_RR = np.zeros(50)
    accumulated_r_SF = np.zeros(50)

    p_SF_all = []
    r_SF_all = []
    p_RR_all = []
    r_RR_all = []

    ite_number = 10
    for index in range(1, ite_number+1):
        file_name = f'EDF4_data/StructureCoefficient_RR_DB_30_degree{deg}_{index}_M{M_value}_u_variation.txt'
        data = _loadtxt(file_name)
        gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

        filtered_indices = np.where((gamma_values == 1.0))
        u_values_filtered = u_values[filtered_indices]
        lambda1_filtered = lambda1_values[filtered_indices]
        lambda2_filtered = lambda2_values[filtered_indices]
        lambda3_filtered = lambda3_values[filtered_indices]

        p_values, r_values = [], []
        for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
            p, r =  _ultimatum_frequency(l1, l2, l3, selection_intensity)
            p_values.append(p)
            r_values.append(r)

        accumulated_p_RR += p_values
        accumulated_r_RR += r_values

        p_RR_all.append(p_values)
        r_RR_all.append(r_values)

        file_name = f'EDF4_data/StructureCoefficient_SF_DB_30_degree{deg}_{index}_M{M_value}_u_variation.txt'
        data = _loadtxt(file_name)
        gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

        filtered_indices = np.where((gamma_values == gamma))
        u_values_filtered_SF = u_values[filtered_indices]
        lambda1_filtered = lambda1_values[filtered_indices]
        lambda2_filtered = lambda2_values[filtered_indices]
        lambda3_filtered = lambda3_values[filtered_indices]

        p_values_SF, r_values_SF = [], []
        for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
            p, r = _ultimatum_frequency(l1, l2, l3, selection_intensity)
            p_values_SF.append(p)
            r_values_SF.append(r)

        accumulated_p_SF += p_values_SF
        accumulated_r_SF += r_values_SF

        p_SF_all.append(p_values_SF)
        r_SF_all.append(r_values_SF)

    accumulated_p_RR /= ite_number
    accumulated_p_SF /= ite_number
    accumulated_r_RR /= ite_number
    accumulated_r_SF /= ite_number

    p_SF_all = np.array(p_SF_all)
    r_SF_all = np.array(r_SF_all)
    p_RR_all = np.array(p_RR_all)
    r_RR_all = np.array(r_RR_all)

    error_margin_RR_p = np.std(p_RR_all, axis=0)
    error_margin_SF_p = np.std(p_SF_all, axis=0)
    error_margin_RR_r = np.std(r_RR_all, axis=0)
    error_margin_SF_r = np.std(r_SF_all, axis=0)

    plt.fill_between(u_values_filtered, accumulated_p_RR - error_margin_RR_p, accumulated_p_RR + error_margin_RR_p,
                     color=colors[1], alpha=0.2)
    plt.fill_between(u_values_filtered, accumulated_r_RR - error_margin_RR_r, accumulated_r_RR + error_margin_RR_r,
                     color=colors[1], alpha=0.2)

    plt.fill_between(u_values_filtered, accumulated_p_SF - error_margin_SF_p, accumulated_p_SF + error_margin_SF_p,
                     color=colors[0], alpha=0.2)
    plt.fill_between(u_values_filtered, accumulated_r_SF - error_margin_SF_r, accumulated_r_SF + error_margin_SF_r,
                     color=colors[0], alpha=0.2)

    plt.plot(u_values_filtered, accumulated_p_RR, label=rf'RR, $\langle p \rangle$', color=colors[1], linewidth=2.0)
    plt.plot(u_values_filtered, accumulated_r_RR, label=rf'RR, $\langle q \rangle$', color=colors[1], linewidth=2.0, linestyle='--')
    plt.plot(u_values_filtered, accumulated_p_SF, label=rf'BA, $\langle p \rangle$', color=colors[0], linewidth=2.0)
    plt.plot(u_values_filtered, accumulated_r_SF, label=rf'BA, $\langle q \rangle$', color=colors[0], linewidth=2.0, linestyle='--')

    plt.xlim(1e-3, 1)
    plt.xscale('log')
    plt.xlabel(r'Mutation rate, $\mu$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$\overline{{M}}={M_value}, \gamma={gamma}$')
    plt.legend(loc='best', fontsize = 12)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))


def ultimatum_vs_gamma_by_network(file_pattern, deg_values, M_numbers,  mutation_rates,selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))
    colors = ['#c1272c', '#0070bb']
    M_number = M_numbers[0]

    for i, mutation_rate in enumerate(mutation_rates):
        for deg in deg_values:
            file_name = file_pattern.format(deg=deg, M_number=M_number)

            data = _loadtxt(file_name)
            gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

            filtered_indices = np.where(u_values == mutation_rate)
            gamma_values_filtered = gamma_values[filtered_indices]
            lambda1_filtered = lambda1_values[filtered_indices]
            lambda2_filtered = lambda2_values[filtered_indices]
            lambda3_filtered = lambda3_values[filtered_indices]

            phi_values = []
            omega_values = []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                phi,omega = _ultimatum_frequency(l1, l2, l3, selection_intensity)
                phi_values.append(phi)
                omega_values.append(omega)

            plt.plot(gamma_values_filtered, phi_values, linewidth=2.0, label=rf'SF, $\langle p \rangle$', color=colors[i], linestyle='-')
            plt.plot(gamma_values_filtered, omega_values, linewidth=2.0, label=rf'SF, $\langle q \rangle$', color=colors[i], linestyle='--')

    file_name = "EDF4_data/SC_RR_DB_30_degree4_1_M_variation.txt"
    data = _loadtxt(file_name)
    gamma_values, u_values, M_values, lambda1_values, lambda2_values, lambda3_values = data.T

    filtered_indices = np.where((u_values == mutation_rate) & (M_values == M_number))
    lambda1_filtered = lambda1_values[filtered_indices]
    lambda2_filtered = lambda2_values[filtered_indices]
    lambda3_filtered = lambda3_values[filtered_indices]

    phi_values = []
    omega_values = []
    for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
        phi,omega = _ultimatum_frequency(l1, l2, l3, selection_intensity)
        phi_values.append(phi)
        omega_values.append(omega)

    phi_values = np.repeat(phi_values, len(gamma_values_filtered))
    omega_values = np.repeat(omega_values, len(gamma_values_filtered))
    plt.plot(gamma_values_filtered, phi_values, linewidth=2.0, label=rf'RR, $\langle p \rangle$', color=colors[1], linestyle='-')
    plt.plot(gamma_values_filtered, omega_values, linewidth=2.0, label=rf'RR, $\langle q \rangle$', color=colors[1], linestyle='--')

    plt.xlim(-4,4)
    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

    plt.axvline(x=1, linewidth = 1.5, color='grey', linestyle='--')

    plt.xlabel(r'$\gamma$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$\overline{{M}}={M_number}$', fontsize = 14)
    plt.legend(fontsize = 12)


def stag_hunt_vs_mutation_with_simulation(file_pattern, deg_values, M_numbers, gamma, sigma, selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))
    colors = ['#c1272c',  '#0070bb']

    for i, M_number in enumerate(M_numbers):
        for deg in deg_values:
            file_name = file_pattern.format(deg=deg, M_number=M_number)
            data = _loadtxt(file_name)
            gamma_values, u_values, K1_values, K2_values, bc_values = data.T

            filtered_indices = np.where((gamma_values == 1.0))
            u_values_filtered = u_values[filtered_indices]
            K1_filtered = K1_values[filtered_indices]
            K2_filtered = K2_values[filtered_indices]

            R1 = (K1_filtered + K2_filtered)/4
            R2 = (K1_filtered - K2_filtered)/4
            p_values = 1/2 + selection_intensity /2 *1*( (sigma-1)*R1 -R2 )

            plt.plot(u_values_filtered, p_values, linewidth=2.0, label=rf'$\overline{{M}}={M_number/50}$', color=colors[i], linestyle='-')

    ite = 30
    data50 = np.zeros((5,1))
    data100 = np.zeros((5,1))

    for index in range(1,ite+1):
        filename50 = f'EDF5_data/SHG_M50_selectionIntenstiy0.005_100000000times_{index}.txt'
        filename100 = f'EDF5_data/SHG_M100_gamma1.0_selectionIntenstiy0.005_100000000times_{index}.txt'

        temp50 = _loadtxt(filename50)
        temp100 = _loadtxt(filename100)

        data50 += temp50[:,1][:, np.newaxis]
        data100 += temp100[:,1][:, np.newaxis]

    data50 /= ite * 100000000 * 50
    data100 /= ite * 100000000 * 100

    u_set = [10**(-2.5), 10**(-2), 10**(-1.5), 10**(-1), 10**(-0.5)]
    plt.scatter(u_set, data50[:,0], marker='s', color=colors[0])
    plt.scatter(u_set, data100[:,0], marker='s', color=colors[1])

    plt.xlim(1e-3,1)
    plt.xscale('log')
    plt.xlabel(r'Mutation rate, $\mu$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$\bar{{d}} = {deg}, \gamma = {gamma}$', fontsize = 14)
    plt.legend(loc='upper right')

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))


def stag_hunt_vs_gamma_by_mutation(file_name, deg_values, M_numbers,  mutation_rates,sigma,selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))

    colors = ['#c1272c', '#0070bb']
    M_number = M_numbers[0]

    for i, mutation_rate in enumerate(mutation_rates):
        data = _loadtxt(file_name)
        gamma_values, u_values, K1_values, K2_values, bc_values = data.T

        filtered_indices = np.where(u_values == mutation_rate)
        gamma_values_filtered = gamma_values[filtered_indices]
        K1_filtered = K1_values[filtered_indices]
        K2_filtered = K2_values[filtered_indices]

        R1 = (K1_filtered + K2_filtered)/4
        R2 = (K1_filtered - K2_filtered)/4

        phi_values = 1/2 + selection_intensity /2 *1*( (sigma-1)*R1 -R2 )

        plt.plot(gamma_values_filtered, phi_values, linewidth=2.0, label=rf'$\mu$={mutation_rate}', color=colors[i], linestyle='-')

        if M_number == 30:
            mean_phi_value = np.mean(phi_values)
            plt.axhline(mean_phi_value, color=colors[i], linestyle='-', linewidth=2.0)

    plt.xlim(-4,4)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

    plt.axvline(x=1, linewidth = 1.5, color='grey', linestyle='--')

    plt.xlabel(r'$\gamma$', fontsize = 14)
    plt.ylabel(r'$\langle h \rangle$', fontsize = 14)
    plt.title(fr'$\overline{{M}}={M_number}$', fontsize = 14)
    plt.legend(fontsize = 12)


def stag_hunt_vs_mutation_by_network(deg, M_value, gamma, sigma, selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))

    colors = ['#c1272c', '#0070bb','orange','black']

    accumulated_p_RR = np.zeros(50)
    accumulated_p_SF = np.zeros(50)

    p_SF_all = []
    p_RR_all = []

    ite_number = 10
    for index in range(1, ite_number+1):
        file_name = f'EDF5_data/DonationGame_RR_DB_bcCritical_50_degree{deg}_{index}_M{M_value}.txt'
        data = _loadtxt(file_name)
        gamma_values, u_values, K1_values, K2_values, bc_values = data.T

        filtered_indices = np.where((gamma_values == 1.0))
        u_values_filtered = u_values[filtered_indices]
        K1_filtered = K1_values[filtered_indices]
        K2_filtered = K2_values[filtered_indices]


        R1 = (K1_filtered + K2_filtered)/4
        R2 = (K1_filtered - K2_filtered)/4
        p_values = 1/2 + selection_intensity /2 *1*( (sigma-1)*R1 -R2 )

        p_RR_all.append(p_values)

        accumulated_p_RR += p_values

        file_name = f'EDF5_data/DonationGame_SF_DB_bcCritical_50_degree{deg}_{index}_M{M_value}.txt'
        data = _loadtxt(file_name)
        gamma_values, u_values, K1_values, K2_values, bc_values = data.T

        filtered_indices = np.where((gamma_values == gamma))
        u_values_filtered = u_values[filtered_indices]
        K1_filtered = K1_values[filtered_indices]
        K2_filtered = K2_values[filtered_indices]


        R1 = (K1_filtered + K2_filtered)/4
        R2 = (K1_filtered - K2_filtered)/4
        p_values_SF = 1/2 + selection_intensity /2 *1*( (sigma-1)*R1 -R2 )

        accumulated_p_SF += p_values_SF

        p_SF_all.append(p_values_SF)

    p_values = np.array(p_RR_all)
    p_values_SF = np.array(p_SF_all)

    accumulated_p_RR /= ite_number
    accumulated_p_SF /= ite_number

    error_margin_RR_p = np.std(p_RR_all, axis=0)
    error_margin_SF_p = np.std(p_SF_all, axis=0)

    plt.fill_between(u_values_filtered, accumulated_p_RR - error_margin_RR_p, accumulated_p_RR + error_margin_RR_p,
                     color=colors[1], alpha=0.2)

    plt.fill_between(u_values_filtered, accumulated_p_SF - error_margin_SF_p, accumulated_p_SF + error_margin_SF_p,
                     color=colors[0], alpha=0.2)

    plt.plot(u_values_filtered, accumulated_p_RR, label=rf'RR', color=colors[1], linewidth=2.0)
    plt.plot(u_values_filtered, accumulated_p_SF, label=rf'SF', color=colors[0], linewidth=2.0)

    plt.xlim(1e-3, 1)
    plt.xscale('log')

    plt.xlabel(r'Mutation rate, $\mu$', fontsize = 14)
    plt.ylabel(r'$\langle h \rangle$', fontsize = 14)
    plt.title(fr'$\overline{{M}}={M_value}, \gamma={gamma}$')
    plt.legend(loc='best', fontsize = 12)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))


def stag_hunt_vs_gamma_by_network(file_name, deg_values, M_numbers,  mutation_rates,sigma,selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)
    fig, ax = plt.subplots(figsize=(3.25, 3.25))
    colors = ['#c1272c', '#0070bb']
    M_number = M_numbers[0]

    for i, mutation_rate in enumerate(mutation_rates):
        data = _loadtxt(file_name)
        gamma_values, u_values, K1_values, K2_values, bc_values = data.T

        filtered_indices = np.where(u_values == mutation_rate)
        gamma_values_filtered = gamma_values[filtered_indices]
        K1_filtered = K1_values[filtered_indices]
        K2_filtered = K2_values[filtered_indices]

        R1 = (K1_filtered + K2_filtered)/4
        R2 = (K1_filtered - K2_filtered)/4

        phi_values = 1/2 + selection_intensity /2 *1*( (sigma-1)*R1 -R2 )

        plt.plot(gamma_values_filtered, phi_values, linewidth=2.0, label=rf'SF', color=colors[i], linestyle='-')

    k1_rr = 94.3289017244
    k2_rr = 28.3222623592

    r1_RR = (k1_rr+k2_rr)/4
    r2_RR = (k1_rr-k2_rr)/4

    values_RR = 1/2+selection_intensity /2 *1*( (sigma-1)*r1_RR -r2_RR )

    plt.axhline(y=values_RR, color=colors[1], linestyle='-', linewidth=2.0, label=rf'RR')

    plt.xlim(-4,4)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

    plt.axvline(x=1, linewidth = 1.5, color='grey', linestyle='--')

    plt.xlabel(r'$\gamma$', fontsize = 14)
    plt.ylabel(r'$\langle h \rangle$', fontsize = 14)
    plt.title(fr'$\overline{{M}}={M_number}$', fontsize = 14)
    plt.legend(fontsize = 12)


sigma = 1.5


def _gift_exchange_frequency(lambda1, lambda2, lambda3, selection_intensity, b):
    phi = 1/2 + selection_intensity * (- lambda2 * 1/6 - lambda3 * 1/12)
    omega = 1/2 + selection_intensity * ((b-1)/12 *lambda1 - lambda2 * (b+1)/12 - lambda3 * 1/12 )
    return phi,omega


def gift_exchange_vs_mutation_with_simulation(file_pattern, deg_values, M_numbers, gamma, b, selection_intensity=0.001):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))
    colors = ['#c1272c', '#0070bb']

    for i, M_number in enumerate(M_numbers):
        for deg in deg_values:
            file_name = file_pattern.format(deg=deg, M_number=M_number)
            data = _loadtxt(file_name)
            gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

            filtered_indices = np.where(gamma_values == gamma)
            u_values_filtered = u_values[filtered_indices]
            lambda1_filtered = lambda1_values[filtered_indices]
            lambda2_filtered = lambda2_values[filtered_indices]
            lambda3_filtered = lambda3_values[filtered_indices]

            p_values = []
            q_values = []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                p, q = _gift_exchange_frequency(l1, l2, l3, selection_intensity,b)
                p_values.append(p)
                q_values.append(q)

            plt.plot(u_values_filtered, p_values, linewidth=2.0, label=rf'$\overline{{M}}={M_number/30:.2f}$, $\langle \omega \rangle$', color=colors[i], linestyle='-')
            plt.plot(u_values_filtered, q_values, linewidth=2.0, label=rf'$\overline{{M}}={M_number/30:.2f}$, $\langle \varphi \rangle$', color=colors[i], linestyle='--')

    ite = 30
    data30 = np.zeros((5,2))
    data50 = np.zeros((5,2))

    for index in range(1,ite+1):
        filename30 = f'EDF6_data/GEG_M30_gamma1.0_selectionIntenstiy0.005_100000000times_{index}.txt'
        filename50 = f'EDF6_data/GEG_M50_gamma1.0_selectionIntenstiy0.005_100000000times_{index}.txt'

        temp30 = _loadtxt(filename30)
        temp50 = _loadtxt(filename50)

        data30 += temp30
        data50 += temp50

    data30 /= ite * 100000000 * 30
    data50 /= ite * 100000000 * 50

    u_set = [10**(-2.5), 10**(-2), 10**(-1.5), 10**(-1), 10**(-0.5)]
    plt.scatter(u_set, data30[:,0], marker='s', color=colors[0])
    plt.scatter(u_set, data30[:,1], marker='o', color=colors[0])
    plt.scatter(u_set, data50[:,0], marker='s', color=colors[1])
    plt.scatter(u_set, data50[:,1], marker='o', color=colors[1])

    plt.xlim(1e-3,1)
    plt.ylim(0.46, 0.50)
    plt.xscale('log')
    plt.xlabel(r'Mutation rate, $\mu$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$\bar{{d}} = {deg}, \gamma = {gamma}$', fontsize = 14)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))


def gift_exchange_vs_gamma_by_mutation(file_pattern, deg_values, M_numbers, mutation_rates, b,selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))

    colors = ['#c1272c', '#0070bb']

    M_number = M_numbers[0]

    for i, mutation_rate in enumerate(mutation_rates):
        for deg in deg_values:
            file_name = file_pattern.format(deg=deg, M_number=M_number)

            data = _loadtxt(file_name)
            gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

            filtered_indices = np.where(u_values == mutation_rate)
            gamma_values_filtered = gamma_values[filtered_indices]
            lambda1_filtered = lambda1_values[filtered_indices]
            lambda2_filtered = lambda2_values[filtered_indices]
            lambda3_filtered = lambda3_values[filtered_indices]

            phi_values = []
            omega_values = []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                phi,omega =  _gift_exchange_frequency(l1, l2, l3, selection_intensity,b)
                phi_values.append(phi)
                omega_values.append(omega)

            plt.plot(gamma_values_filtered, phi_values, linewidth=2.0, label=rf'$\mu$={mutation_rate}, $\langle \omega \rangle$', color=colors[i], linestyle='-')
            plt.plot(gamma_values_filtered, omega_values, linewidth=2.0, label=rf'$\mu$={mutation_rate}, $\langle \varphi \rangle$', color=colors[i], linestyle='--')

            if M_number == 30:
                mean_phi_value = np.mean(phi_values)
                mean_omega_value = np.mean(omega_values)
                plt.axhline(mean_phi_value, color=colors[i], linestyle='-', linewidth=2.0)
                plt.axhline(mean_omega_value, color=colors[i], linestyle='--', linewidth=2.0)

    plt.xlim(-4,4)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

    plt.axvline(x=1, linewidth = 1.5, color='grey', linestyle='--')


    plt.xlabel(r'$\gamma$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$\overline{{M}}={M_number}$', fontsize = 14)
    plt.legend(fontsize = 12)


def gift_exchange_vs_mutation_by_network(deg, M_value, gamma, b, selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))

    colors = ['#c1272c', '#0070bb','orange','black']

    accumulated_p_RR = np.zeros(50)
    accumulated_p_SF = np.zeros(50)
    accumulated_r_RR = np.zeros(50)
    accumulated_r_SF = np.zeros(50)

    p_SF_all = []
    r_SF_all = []

    ite_number = 10
    for index in range(1, ite_number+1):
        file_name = f'EDF6_data/StructureCoefficient_RR_DB_30_degree{deg}_{index}_M{M_value}_u_variation.txt'
        data = _loadtxt(file_name)
        gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

        filtered_indices = np.where((gamma_values == 1.0))
        u_values_filtered = u_values[filtered_indices]
        lambda1_filtered = lambda1_values[filtered_indices]
        lambda2_filtered = lambda2_values[filtered_indices]
        lambda3_filtered = lambda3_values[filtered_indices]

        p_values, r_values = [], []
        for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
            p, r =  _gift_exchange_frequency(l1, l2, l3, selection_intensity,b)
            p_values.append(p)
            r_values.append(r)

        accumulated_p_RR += p_values
        accumulated_r_RR += r_values

        p_SF_all.append(p_values)
        r_SF_all.append(r_values)

        file_name = f'EDF6_data/StructureCoefficient_SF_DB_30_degree{deg}_{index}_M{M_value}_u_variation.txt'
        data = _loadtxt(file_name)
        gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

        filtered_indices = np.where((gamma_values == gamma))
        u_values_filtered_SF = u_values[filtered_indices]
        lambda1_filtered = lambda1_values[filtered_indices]
        lambda2_filtered = lambda2_values[filtered_indices]
        lambda3_filtered = lambda3_values[filtered_indices]

        p_values_SF, r_values_SF = [], []
        for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
            p, r = _gift_exchange_frequency(l1, l2, l3, selection_intensity,b)
            p_values_SF.append(p)
            r_values_SF.append(r)

        accumulated_p_SF += p_values_SF
        accumulated_r_SF += r_values_SF

        p_SF_all.append(p_values_SF)
        r_SF_all.append(r_values_SF)

    accumulated_p_RR /= ite_number
    accumulated_p_SF /= ite_number
    accumulated_r_RR /= ite_number
    accumulated_r_SF /= ite_number

    p_SF_all = np.array(p_SF_all)
    r_SF_all = np.array(r_SF_all)

    error_margin_SF_p = np.std(p_SF_all, axis=0)
    error_margin_SF_r = np.std(r_SF_all, axis=0)


    plt.fill_between(u_values_filtered, accumulated_p_SF - error_margin_SF_p, accumulated_p_SF + error_margin_SF_p,
                     color=colors[0], alpha=0.2)
    plt.fill_between(u_values_filtered, accumulated_r_SF - error_margin_SF_r, accumulated_r_SF + error_margin_SF_r,
                     color=colors[0], alpha=0.2)


    plt.plot(u_values_filtered, accumulated_p_RR, label=rf'RR, $\langle \omega \rangle$', color=colors[1], linewidth=2.0)
    plt.plot(u_values_filtered, accumulated_r_RR, label=rf'RR, $\langle \varphi \rangle$', color=colors[1], linewidth=2.0, linestyle='--')
    plt.plot(u_values_filtered, accumulated_p_SF, label=rf'BA, $\langle \omega \rangle$', color=colors[0], linewidth=2.0)
    plt.plot(u_values_filtered, accumulated_r_SF, label=rf'BA, $\langle \varphi \rangle$', color=colors[0], linewidth=2.0, linestyle='--')

    plt.xlim(1e-3, 1e0)
    plt.xscale('log')
    plt.xlabel(r'Mutation rate, $\mu$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$\overline{{M}}={M_value}, \gamma={gamma}$')
    plt.legend(loc='best', fontsize = 12)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))


def gift_exchange_vs_gamma_by_network(file_pattern, deg_values, M_numbers, b, mutation_rates,selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)
    fig, ax = plt.subplots(figsize=(3.25, 3.25))
    colors = ['#c1272c', '#0070bb']
    M_number = M_numbers[0]

    for i, mutation_rate in enumerate(mutation_rates):
        for deg in deg_values:
            file_name = file_pattern.format(deg=deg, M_number=M_number)
            data = _loadtxt(file_name)
            gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

            filtered_indices = np.where(u_values == mutation_rate)
            gamma_values_filtered = gamma_values[filtered_indices]
            lambda1_filtered = lambda1_values[filtered_indices]
            lambda2_filtered = lambda2_values[filtered_indices]
            lambda3_filtered = lambda3_values[filtered_indices]

            phi_values = []
            omega_values = []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                phi,omega = _gift_exchange_frequency(l1, l2, l3, selection_intensity,b)
                phi_values.append(phi)
                omega_values.append(omega)

            plt.plot(gamma_values_filtered, phi_values, linewidth=2.0, label=rf'SF, $\langle \varphi \rangle$', color=colors[i], linestyle='-')
            plt.plot(gamma_values_filtered, omega_values, linewidth=2.0, label=rf'SF, $\langle \omega \rangle$', color=colors[i], linestyle='--')

    file_name = "EDF6_data/SC_RR_DB_30_degree4_1_M_variation.txt"
    data = _loadtxt(file_name)
    gamma_values, u_values, M_values, lambda1_values, lambda2_values, lambda3_values = data.T

    filtered_indices = np.where((u_values == mutation_rate) & (M_values == M_number))
    lambda1_filtered = lambda1_values[filtered_indices]
    lambda2_filtered = lambda2_values[filtered_indices]
    lambda3_filtered = lambda3_values[filtered_indices]

    phi_values = []
    omega_values = []
    for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
        phi,omega = _gift_exchange_frequency(l1, l2, l3, selection_intensity,b)
        phi_values.append(phi)
        omega_values.append(omega)

    phi_values = np.repeat(phi_values, len(gamma_values_filtered))
    omega_values = np.repeat(omega_values, len(gamma_values_filtered))

    plt.plot(gamma_values_filtered, phi_values, linewidth=2.0, label=rf'RR, $\langle \varphi \rangle$', color=colors[1], linestyle='-')
    plt.plot(gamma_values_filtered, omega_values, linewidth=2.0, label=rf'RR, $\langle \omega \rangle$', color=colors[1], linestyle='--')

    plt.xlim(-4,4)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

    plt.axvline(x=1, linewidth = 1.5, color='grey', linestyle='--')

    plt.xlabel(r'$\gamma$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$\overline{{M}}={M_number}$', fontsize = 14)
    plt.legend(fontsize = 12)


g = 2.0


def _dictator_frequency(lambda1, lambda2, lambda3, selection_intensity):
    p = 1/2 + selection_intensity * (- lambda2 * 1/6 - lambda3 * 1/12)
    return p


def dictator_vs_mutation_with_simulation(file_pattern, deg_values, M_numbers, gamma, selection_intensity=0.001):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))
    colors = ['#c1272c', '#0070bb']

    for i, M_number in enumerate(M_numbers):
        for deg in deg_values:
            file_name = file_pattern.format(deg=deg, M_number=M_number)
            data = _loadtxt(file_name)
            gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

            filtered_indices = np.where(gamma_values == gamma)
            u_values_filtered = u_values[filtered_indices]
            lambda1_filtered = lambda1_values[filtered_indices]
            lambda2_filtered = lambda2_values[filtered_indices]
            lambda3_filtered = lambda3_values[filtered_indices]

            p_values = []

            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                p = _dictator_frequency(l1, l2, l3, selection_intensity)
                p_values.append(p)

            plt.plot(u_values_filtered, p_values, linewidth=2.0, label=rf'$\overline{{M}}={M_number/30:.2f}$', color=colors[i], linestyle='-')


    ite = 30
    data30 = np.zeros(5)
    data50 = np.zeros(5)

    for index in range(1,ite+1):
        filename30 = f'EDF7_data/DTG_M30_gamma1.0_selectionIntenstiy0.005_100000000times_{index}.txt'
        filename50 = f'EDF7_data/DTG_M50_gamma1.0_selectionIntenstiy0.005_100000000times_{index}.txt'

        temp30 = _loadtxt(filename30)
        temp50 = _loadtxt(filename50)

        data30 += temp30
        data50 += temp50

    data30 /= ite * 100000000 * 30
    data50 /= ite * 100000000 * 50

    u_set = [10**(-2.5), 10**(-2), 10**(-1.5), 10**(-1), 10**(-0.5)]
    plt.scatter(u_set, data30, marker='s', color=colors[0])
    plt.scatter(u_set, data50, marker='s', color=colors[1])

    plt.xlim(1e-3,1)
    plt.ylim(0.462, 0.503)
    plt.xscale('log')
    plt.xlabel(r'Mutation rate, $\mu$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$\bar{{d}} = {deg}, \gamma = {gamma}$', fontsize = 14)
    plt.legend(loc='upper right')

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))


def dictator_vs_gamma_by_mutation(file_pattern, deg_values, M_numbers, mutation_rates,selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))

    colors = ['#c1272c', '#0070bb']

    M_number = M_numbers[0]

    for i, mutation_rate in enumerate(mutation_rates):
        for deg in deg_values:
            file_name = file_pattern.format(deg=deg, M_number=M_number)
            data = _loadtxt(file_name)
            gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T
            filtered_indices = np.where(u_values == mutation_rate)
            gamma_values_filtered = gamma_values[filtered_indices]
            lambda1_filtered = lambda1_values[filtered_indices]
            lambda2_filtered = lambda2_values[filtered_indices]
            lambda3_filtered = lambda3_values[filtered_indices]

            phi_values = []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                phi = _dictator_frequency(l1, l2, l3, selection_intensity)
                phi_values.append(phi)

            plt.plot(gamma_values_filtered, phi_values, linewidth=2.0, label=rf'$\mu$={mutation_rate}, $\langle p \rangle$', color=colors[i], linestyle='-')

            if M_number == 30:
                mean_phi_value = np.mean(phi_values)
                plt.axhline(mean_phi_value, color=colors[i], linestyle='-', linewidth=2.0)

    plt.xlim(-4,4)
    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

    plt.axvline(x=1, linewidth = 1.5, color='grey', linestyle='--')

    plt.xlabel(r'$\gamma$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$\overline{{M}}={M_number}$', fontsize = 14)
    plt.legend(fontsize = 12)


def dictator_vs_mutation_by_network(deg, M_value, gamma, selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)
    fig, ax = plt.subplots(figsize=(3.25, 3.25))
    colors = ['#c1272c', '#0070bb','orange','black']

    accumulated_p_RR = np.zeros(50)
    accumulated_p_SF = np.zeros(50)

    p_SF_all = []
    p_RR_all = []

    ite_number = 10
    for index in range(1, ite_number+1):
        file_name = f'EDF7_data/StructureCoefficient_RR_DB_30_degree{deg}_{index}_M{M_value}_u_variation.txt'
        data = _loadtxt(file_name)
        gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

        filtered_indices = np.where((gamma_values == 1.0))
        u_values_filtered = u_values[filtered_indices]
        lambda1_filtered = lambda1_values[filtered_indices]
        lambda2_filtered = lambda2_values[filtered_indices]
        lambda3_filtered = lambda3_values[filtered_indices]

        p_values = []
        for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
            p = _dictator_frequency(l1, l2, l3, selection_intensity)
            p_values.append(p)

        accumulated_p_RR += p_values

        p_RR_all.append(p_values)
        file_name = f'EDF7_data/StructureCoefficient_SF_DB_30_degree{deg}_{index}_M{M_value}_u_variation.txt'
        data = _loadtxt(file_name)
        gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

        filtered_indices = np.where((gamma_values == gamma))
        u_values_filtered_SF = u_values[filtered_indices]
        lambda1_filtered = lambda1_values[filtered_indices]
        lambda2_filtered = lambda2_values[filtered_indices]
        lambda3_filtered = lambda3_values[filtered_indices]

        p_values_SF = []
        for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
            p = _dictator_frequency(l1, l2, l3, selection_intensity)
            p_values_SF.append(p)

        accumulated_p_SF += p_values_SF
        p_SF_all.append(p_values_SF)

    accumulated_p_RR /= ite_number
    accumulated_p_SF /= ite_number

    p_RR_all = np.array(p_RR_all)
    p_SF_all = np.array(p_SF_all)

    error_margin_RR_p = np.std(p_RR_all,axis=0)
    error_margin_SF_p = np.std(p_SF_all,axis=0)

    plt.fill_between(u_values_filtered, accumulated_p_RR - error_margin_RR_p, accumulated_p_RR + error_margin_RR_p,
                     color=colors[1], alpha=0.2)

    plt.fill_between(u_values_filtered, accumulated_p_SF - error_margin_SF_p, accumulated_p_SF + error_margin_SF_p,
                     color=colors[0], alpha=0.2)

    plt.plot(u_values_filtered, accumulated_p_RR, label=rf'RR, $\langle p \rangle$', color=colors[1], linewidth=2.0)
    plt.plot(u_values_filtered, accumulated_p_SF, label=rf'BA, $\langle p \rangle$', color=colors[0], linewidth=2.0)

    plt.xlim(1e-3, 1)
    plt.xscale('log')

    plt.xlabel(r'Mutation rate, $\mu$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$\overline{{M}}={M_value}, \gamma={gamma}$')
    plt.legend(loc='best', fontsize = 12)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))


def dictator_vs_gamma_by_network(file_pattern, deg_values, M_numbers,  mutation_rates,selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)
    fig, ax = plt.subplots(figsize=(3.25, 3.25))
    colors = ['#c1272c', '#0070bb']
    M_number = M_numbers[0]

    for i, mutation_rate in enumerate(mutation_rates):
        for deg in deg_values:
            file_name = file_pattern.format(deg=deg, M_number=M_number)
            data = _loadtxt(file_name)
            gamma_values, u_values, lambda1_values, lambda2_values, lambda3_values = data.T

            filtered_indices = np.where(u_values == mutation_rate)
            gamma_values_filtered = gamma_values[filtered_indices]
            lambda1_filtered = lambda1_values[filtered_indices]
            lambda2_filtered = lambda2_values[filtered_indices]
            lambda3_filtered = lambda3_values[filtered_indices]

            phi_values = []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                phi = _dictator_frequency(l1, l2, l3, selection_intensity)
                phi_values.append(phi)

            plt.plot(gamma_values_filtered, phi_values, linewidth=2.0, label=rf'SF, $\langle p \rangle$', color=colors[i], linestyle='-')

    file_name = "EDF7_data/SC_RR_DB_30_degree4_1_M_variation.txt"
    data = _loadtxt(file_name)
    gamma_values, u_values, M_values, lambda1_values, lambda2_values, lambda3_values = data.T

    filtered_indices = np.where((u_values == mutation_rate) & (M_values == M_number))
    lambda1_filtered = lambda1_values[filtered_indices]
    lambda2_filtered = lambda2_values[filtered_indices]
    lambda3_filtered = lambda3_values[filtered_indices]

    phi_values = []

    for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
        phi = _dictator_frequency(l1, l2, l3, selection_intensity)
        phi_values.append(phi)

    phi_values = np.repeat(phi_values, len(gamma_values_filtered))
    plt.plot(gamma_values_filtered, phi_values, linewidth=2.0, label=rf'RR, $\langle p \rangle$', color=colors[1], linestyle='-')

    plt.xlim(-4,4)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))

    plt.axvline(x=1, linewidth = 1.5, color='grey', linestyle='--')

    plt.xlabel(r'$\gamma$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$\overline{{M}}={M_number}$', fontsize = 14)
    plt.legend(fontsize = 12)


def panel_a():
    trust_vs_mutation_with_simulation("EDF3_data/StructureCoefficient_SF_DB_30_degree{deg}_1_M{M_number}_u_variation.txt", [4], [30, 40, 50, 60], 1.5 ,1.0,0.005)


def panel_b():
    trust_vs_gamma_by_mutation("EDF3_data/StructureCoefficient_SF_DB_30_degree{deg}_1_M{M_number}_gamma_variation.txt", [4], [50], 1.5 ,[0.01,0.1], 0.005)


def panel_c():
    trust_vs_mutation_by_network(4, 1.5, 50, 1.0, 0.005)


def panel_d():
    trust_vs_gamma_by_network("EDF3_data/StructureCoefficient_SF_DB_30_degree{deg}_1_M{M_number}_gamma_variation.txt", [4], [50], 1.5 ,[0.01], 0.005)


def panel_e():
    ultimatum_vs_mutation_with_simulation("EDF4_data/StructureCoefficient_SF_DB_30_degree{deg}_1_M{M_number}_u_variation.txt", [4], [30, 40, 50, 60], 1.0,0.005)


def panel_f():
    ultimatum_vs_gamma_by_mutation("EDF4_data/StructureCoefficient_SF_DB_30_degree{deg}_1_M{M_number}_gamma_variation.txt", [4], [50], [0.01,0.1], 0.005)


def panel_g():
    ultimatum_vs_mutation_by_network(4, 50, 1.0, 0.005)


def panel_h():
    ultimatum_vs_gamma_by_network("EDF4_data/StructureCoefficient_SF_DB_30_degree{deg}_1_M{M_number}_gamma_variation.txt", [4], [50], [0.01], 0.005)


def panel_i():
    stag_hunt_vs_mutation_with_simulation("EDF5_data/SF_DB_bcCritical_50_degree{deg}_1_M{M_number}.txt", [4], [50, 100], 1.0,sigma, 0.005)


def panel_j():
    stag_hunt_vs_gamma_by_mutation("EDF5_data/SF_DB_bcCritical_50_degree4_1_M100_gammaVariation.txt", [4],[100], [0.01,0.1], sigma,  0.005)


def panel_k():
    stag_hunt_vs_mutation_by_network(4, 100, 1.0, sigma,  0.005)


def panel_l():
    stag_hunt_vs_gamma_by_network("EDF5_data/SF_DB_bcCritical_50_degree4_1_M100_gammaVariation.txt", [4],[100], [0.01], sigma,  0.005)


def panel_m():
    gift_exchange_vs_mutation_with_simulation("EDF6_data/StructureCoefficient_SF_DB_30_degree{deg}_1_M{M_number}_u_variation.txt", [4], [30,  50], 1.0, g, 0.005)


def panel_n():
    gift_exchange_vs_gamma_by_mutation("EDF6_data/StructureCoefficient_SF_DB_30_degree{deg}_1_M{M_number}_gamma_variation.txt", [4], [50], [0.01,0.1], g, 0.005)


def panel_o():
    gift_exchange_vs_mutation_by_network(4, 50, 1.0, g, 0.005)


def panel_p():
    gift_exchange_vs_gamma_by_network("EDF6_data/StructureCoefficient_SF_DB_30_degree{deg}_1_M{M_number}_gamma_variation.txt", [4], [50], g ,[0.01], 0.005)


def panel_q():
    dictator_vs_mutation_with_simulation("EDF7_data/StructureCoefficient_SF_DB_30_degree{deg}_1_M{M_number}_u_variation.txt", [4], [30,  50,], 1.0,0.005)


def panel_r():
    dictator_vs_gamma_by_mutation("EDF7_data/StructureCoefficient_SF_DB_30_degree{deg}_1_M{M_number}_gamma_variation.txt", [4], [50], [0.01,0.1], 0.005)


def panel_s():
    dictator_vs_mutation_by_network(4, 50, 1.0, 0.005)


def panel_t():
    dictator_vs_gamma_by_network("EDF7_data/StructureCoefficient_SF_DB_30_degree{deg}_1_M{M_number}_gamma_variation.txt", [4], [50], [0.01], 0.005)


if __name__ == "__main__":
    output = Path("panels")
    output.mkdir(exist_ok=True)
    for plot in (panel_a, panel_b, panel_c, panel_d, panel_e, panel_f, panel_g, panel_h, panel_i, panel_j, panel_k, panel_l, panel_m, panel_n, panel_o, panel_p, panel_q, panel_r, panel_s, panel_t,):
        with plt.rc_context():
            plot()
            figures = plt.get_fignums()
            for number, figure in enumerate(figures, 1):
                suffix = f"_{number}" if len(figures) > 1 else ""
                plt.figure(figure).savefig(output / f"{plot.__name__}{suffix}.svg", bbox_inches="tight")
            plt.close("all")
