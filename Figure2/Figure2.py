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


def _exists(filename):
    return _data_path(filename).is_file()


ITE_NUMBER = 50

EXPECTED_M_COUNT = 151


def load_lambda_data(file_name, gamma_value, mutation_rate, label):
    if not _exists(file_name):
        return None

    data = _loadtxt(file_name)
    gamma_values, u_values, M_values, lambda1_values, lambda2_values, lambda3_values = data.T
    filtered_indices = np.where(np.isclose(u_values, mutation_rate) & np.isclose(gamma_values, gamma_value))
    M_values_filtered = M_values[filtered_indices]
    lambda1_filtered = lambda1_values[filtered_indices]
    lambda2_filtered = lambda2_values[filtered_indices]
    lambda3_filtered = lambda3_values[filtered_indices]

    if len(M_values_filtered) != EXPECTED_M_COUNT:
        return None

    return M_values_filtered, lambda1_filtered, lambda2_filtered, lambda3_filtered


def trustGame_pr_frequency_continual(lambda1, lambda2, lambda3, selection_intensity, b):
    p = 1/2 + selection_intensity * ( lambda1 * 1/12 * (b-1)     - lambda2 * 1/12 + lambda3 * (b-2)/24)
    r = 1/2 + selection_intensity * ( lambda2 * (-b/12)  - lambda3*(b/24) )
    return p,r


def plot_M_trustGame(deg, b, mutation_rate, gamma, selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))

    colors = ['#c1272c', '#0070bb','orange','black']

    accumulated_p_RR = np.zeros(151)
    accumulated_p_SF = np.zeros(151)
    accumulated_r_RR = np.zeros(151)
    accumulated_r_SF = np.zeros(151)

    p_SF_all = []
    r_SF_all = []
    p_RR_all = []
    r_RR_all = []

    ite_number = ITE_NUMBER
    for index in range(1, ite_number+1):

        file_name = f'data_M_vs_lambda1_2_3/SC_RR_DB_200_degree{deg}_{index}_M_variation.txt'
        loaded = load_lambda_data(file_name, 1.0, mutation_rate, f"RR graph {index}")
        if loaded is not None:
            M_values_filtered, lambda1_filtered, lambda2_filtered, lambda3_filtered = loaded

            p_values, r_values = [], []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                p, r = trustGame_pr_frequency_continual(l1, l2, l3, selection_intensity, b)
                p_values.append(p)
                r_values.append(r)


            accumulated_p_RR += p_values
            accumulated_r_RR += r_values

            p_RR_all.append(p_values)
            r_RR_all.append(r_values)


        file_name = f'data_M_vs_lambda1_2_3/SC_SF_DB_200_degree{deg}_{index}_gamma1.0_M_variation.txt'
        loaded = load_lambda_data(file_name, gamma, mutation_rate, f"SF graph {index}")
        if loaded is not None:
            M_values_filtered_SF, lambda1_filtered, lambda2_filtered, lambda3_filtered = loaded

            p_values_SF, r_values_SF = [], []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                p, r = trustGame_pr_frequency_continual(l1, l2, l3, selection_intensity, b)
                p_values_SF.append(p)
                r_values_SF.append(r)

            accumulated_p_SF += p_values_SF
            accumulated_r_SF += r_values_SF

            p_SF_all.append(p_values_SF)
            r_SF_all.append(r_values_SF)


    if len(p_RR_all) == 0 or len(p_SF_all) == 0:
        raise ValueError("No valid RR or SF data loaded for trust game")
    accumulated_p_RR /= len(p_RR_all)
    accumulated_p_SF /= len(p_SF_all)
    accumulated_r_RR /= len(r_RR_all)
    accumulated_r_SF /= len(r_SF_all)

    p_RR_all = np.array(p_RR_all)
    r_RR_all = np.array(r_RR_all)
    p_SF_all = np.array(p_SF_all)
    r_SF_all = np.array(r_SF_all)


    error_margin_RR_p = np.std(p_RR_all, axis=0)
    error_margin_SF_p = np.std(p_SF_all, axis=0)
    error_margin_RR_r = np.std(r_RR_all, axis=0)
    error_margin_SF_r = np.std(r_SF_all, axis=0)

    M_values_filtered /= 200


    plt.fill_between(M_values_filtered, accumulated_p_RR - error_margin_RR_p, accumulated_p_RR + error_margin_RR_p,
                     color=colors[1], alpha=0.2)
    plt.fill_between(M_values_filtered, accumulated_r_RR - error_margin_RR_r, accumulated_r_RR + error_margin_RR_r,
                     color=colors[1], alpha=0.2)

    plt.fill_between(M_values_filtered, accumulated_p_SF - error_margin_SF_p, accumulated_p_SF + error_margin_SF_p,
                     color=colors[0], alpha=0.2)
    plt.fill_between(M_values_filtered, accumulated_r_SF - error_margin_SF_r, accumulated_r_SF + error_margin_SF_r,
                     color=colors[0], alpha=0.2)


    plt.plot(M_values_filtered, accumulated_p_RR, label=rf'RR, $\langle p \rangle$', color=colors[1], linewidth=2.0)
    plt.plot(M_values_filtered, accumulated_r_RR, label=rf'RR, $\langle r \rangle$', color=colors[1], linewidth=2.0, linestyle='--')
    plt.plot(M_values_filtered, accumulated_p_SF, label=rf'SF, $\langle p \rangle$', color=colors[0], linewidth=2.0)
    plt.plot(M_values_filtered, accumulated_r_SF, label=rf'SF, $\langle r \rangle$', color=colors[0], linewidth=2.0, linestyle='--')


    plt.xlim(1, 4)


    plt.xlabel(r'$\overline{M}$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$u={mutation_rate}, \gamma={gamma}$')
    plt.legend(loc='best', fontsize = 12)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))


def ultimatumGame_pq_frequency_discrete(lambda1, lambda2, lambda3, selection_intensity, k=11):
    p_lambda1_coeff = 1 / 12 + 1 / (12 * k)
    p_lambda2_coeff = -5 / 12 + 7 / (12 * k) + (k - 3) * (2 * k - 1) / (6 * k * (k - 1))
    p_lambda3_coeff = 1 / (12 * k) - 1 / (6 * (k - 1))
    q_lambda1_coeff = -1 / 12 - 1 / (12 * k)
    q_lambda2_coeff = -1 / (6 * (k - 1)) - 1 / (12 * k)
    q_lambda3_coeff = 1 / (12 * (k - 1)) - 1 / (12 * k) - 1 / 24
    p = 1 / 2 + selection_intensity * (
        lambda1 * p_lambda1_coeff + lambda2 * p_lambda2_coeff + lambda3 * p_lambda3_coeff
    )
    q = 1 / 2 + selection_intensity * (
        lambda1 * q_lambda1_coeff + lambda2 * q_lambda2_coeff + lambda3 * q_lambda3_coeff
    )
    return p, q


def plot_M_ultimatumGame_discrete(deg,  mutation_rate, gamma, selection_intensity=0.005, k = 11):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))


    colors = ['#c1272c', '#0070bb','orange','black']


    accumulated_p_RR = np.zeros(151)
    accumulated_p_SF = np.zeros(151)
    accumulated_r_RR = np.zeros(151)
    accumulated_r_SF = np.zeros(151)

    p_RR_all = []
    r_RR_all = []
    p_SF_all = []
    r_SF_all = []

    ite_number = ITE_NUMBER
    for index in range(1, ite_number+1):

        file_name = f'data_M_vs_lambda1_2_3/SC_RR_DB_200_degree{deg}_{index}_M_variation.txt'
        loaded = load_lambda_data(file_name, 1.0, mutation_rate, f"RR graph {index}")
        if loaded is not None:
            M_values_filtered, lambda1_filtered, lambda2_filtered, lambda3_filtered = loaded

            p_values, r_values = [], []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                p, r = ultimatumGame_pq_frequency_discrete(l1, l2, l3, selection_intensity, k)
                p_values.append(p)
                r_values.append(r)


            accumulated_p_RR += p_values
            accumulated_r_RR += r_values

            p_RR_all.append(p_values)
            r_RR_all.append(r_values)


        file_name = f'data_M_vs_lambda1_2_3/SC_SF_DB_200_degree{deg}_{index}_gamma1.0_M_variation.txt'
        loaded = load_lambda_data(file_name, gamma, mutation_rate, f"SF graph {index}")
        if loaded is not None:
            M_values_filtered_SF, lambda1_filtered, lambda2_filtered, lambda3_filtered = loaded

            p_values_SF, r_values_SF = [], []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                p, r = ultimatumGame_pq_frequency_discrete(l1, l2, l3, selection_intensity, k)
                p_values_SF.append(p)
                r_values_SF.append(r)

            accumulated_p_SF += p_values_SF
            accumulated_r_SF += r_values_SF

            p_SF_all.append(p_values_SF)
            r_SF_all.append(r_values_SF)


    if len(p_RR_all) == 0 or len(p_SF_all) == 0:
        raise ValueError("No valid RR or SF data loaded for ultimatum game")
    accumulated_p_RR /= len(p_RR_all)
    accumulated_p_SF /= len(p_SF_all)
    accumulated_r_RR /= len(r_RR_all)
    accumulated_r_SF /= len(r_SF_all)

    p_RR_all = np.array(p_RR_all)
    r_RR_all = np.array(r_RR_all)
    p_SF_all = np.array(p_SF_all)
    r_SF_all = np.array(r_SF_all)


    error_margin_RR_p = np.std(p_RR_all, axis=0)
    error_margin_SF_p = np.std(p_SF_all, axis=0)
    error_margin_RR_q = np.std(r_RR_all, axis=0)
    error_margin_SF_q = np.std(r_SF_all, axis=0)

    M_values_filtered /= 200


    plt.fill_between(M_values_filtered, accumulated_p_RR - error_margin_RR_p, accumulated_p_RR + error_margin_RR_p,
                     color=colors[1], alpha=0.2)
    plt.fill_between(M_values_filtered, accumulated_r_RR - error_margin_RR_q, accumulated_r_RR + error_margin_RR_q,
                     color=colors[1], alpha=0.2)

    plt.fill_between(M_values_filtered, accumulated_p_SF - error_margin_SF_p, accumulated_p_SF + error_margin_SF_p,
                     color=colors[0], alpha=0.2)
    plt.fill_between(M_values_filtered, accumulated_r_SF - error_margin_SF_q, accumulated_r_SF + error_margin_SF_q,
                     color=colors[0], alpha=0.2)


    plt.plot(M_values_filtered, accumulated_p_RR, label=rf'RR, $\langle p \rangle$', color=colors[1], linewidth=2.0)
    plt.plot(M_values_filtered, accumulated_r_RR, label=rf'RR, $\langle q \rangle$', color=colors[1], linewidth=2.0, linestyle='--')
    plt.plot(M_values_filtered, accumulated_p_SF, label=rf'SF, $\langle p \rangle$', color=colors[0], linewidth=2.0)
    plt.plot(M_values_filtered, accumulated_r_SF, label=rf'SF, $\langle q \rangle$', color=colors[0], linewidth=2.0, linestyle='--')


    plt.xlim(1, 4)


    plt.xlabel(r'$\overline{M}$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$u={mutation_rate}, \gamma={gamma}$')


    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))


def plot_M_donationGame(gamma, mut, degree):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))

    accumulated_RR = []
    accumulated_SF = []
    M_values = None

    ite_number = ITE_NUMBER
    for index in range(1, ite_number+1):
        filenameSF = f'data_M_vs_lambda1_2_3/SC_SF_DB_200_degree{degree}_{index}_gamma1.0_M_variation.txt'
        loaded = load_lambda_data(filenameSF, gamma, mut, f"SF graph {index}")
        if loaded is not None:
            M_values, lambda1_values, lambda2_values, lambda3_values = loaded
            bc_values = (lambda1_values + lambda2_values + lambda3_values) / (lambda1_values- lambda2_values)
            accumulated_SF.append(bc_values)

        filenameRR = f'data_M_vs_lambda1_2_3/SC_RR_DB_200_degree{degree}_{index}_M_variation.txt'
        loaded = load_lambda_data(filenameRR, 1.0, mut, f"RR graph {index}")
        if loaded is not None:
            M_values_RR, lambda1_values, lambda2_values, lambda3_values = loaded
            if M_values is None:
                M_values = M_values_RR
            bc_values = (lambda1_values + lambda2_values + lambda3_values) / (lambda1_values- lambda2_values)
            accumulated_RR.append(bc_values)


    if len(accumulated_RR) == 0 or len(accumulated_SF) == 0:
        raise ValueError("No valid RR or SF data loaded for donation game")
    accumulated_RR = np.array(accumulated_RR)
    accumulated_SF = np.array(accumulated_SF)
    mean_SF = np.mean(accumulated_SF, axis=0)
    std_SF = np.std(accumulated_SF, axis=0)
    mean_RR = np.mean(accumulated_RR, axis=0)
    std_RR = np.std(accumulated_RR, axis=0)

    M_values /= 200


    plt.plot(M_values, mean_SF, color='#c1272c', label='SF', linewidth=2.0)
    plt.fill_between(M_values, mean_SF - std_SF, mean_SF + std_SF, color='#c1272c', alpha=0.2)

    plt.plot(M_values, mean_RR, color='#0070bb', label='RR', linewidth=2.0)
    plt.fill_between(M_values, mean_RR - std_RR, mean_RR + std_RR, color='#0070bb', alpha=0.2)


    plt.xlabel(r'$\overline{M}$', fontsize = 14)
    plt.ylabel(r'Critical ratio, $(b/c)^{\ast}$', fontsize = 14)
    plt.title(rf'$\bar{{d}} = {degree} , \gamma={gamma}, \mu = {mut}$')
    plt.legend()
    plt.xlim(1,4)


def plot_M_stagHuntGame(gamma, mut, degree, sigma, b, delta=0.001):
    accumulated_RR = []
    accumulated_SF = []
    M_values = None


    fig, ax = plt.subplots(figsize=(3.25, 3.25))

    for index in range(1, ITE_NUMBER+1):
        filenameSF = f'data_M_vs_lambda1_2_3/SC_SF_DB_200_degree{degree}_{index}_gamma1.0_M_variation.txt'
        loaded = load_lambda_data(filenameSF, gamma, mut, f"SF graph {index}")
        if loaded is not None:
            M_values, lambda1_values, lambda2_values, lambda3_values = loaded
            K1_values = lambda1_values + lambda2_values + lambda3_values
            K2_values = lambda1_values - lambda2_values

            R1 = (K1_values + K2_values)/4
            R2 = (K1_values - K2_values)/4
            accumulated_SF.append(1/2 + delta /2 *b*( (sigma-1)*R1 -R2 ))

        filenameRR = f'data_M_vs_lambda1_2_3/SC_RR_DB_200_degree{degree}_{index}_M_variation.txt'
        loaded = load_lambda_data(filenameRR, 1.0, mut, f"RR graph {index}")
        if loaded is not None:
            M_values_RR, lambda1_values, lambda2_values, lambda3_values = loaded
            if M_values is None:
                M_values = M_values_RR
            K1_values = lambda1_values + lambda2_values + lambda3_values
            K2_values = lambda1_values - lambda2_values
            R1 = (K1_values + K2_values)/4
            R2 = (K1_values - K2_values)/4

            accumulated_RR.append(1/2 + delta /2 *b*( (sigma-1)*R1 -R2 ))


    if len(accumulated_RR) == 0 or len(accumulated_SF) == 0:
        raise ValueError("No valid RR or SF data loaded for stag hunt game")
    accumulated_RR = np.array(accumulated_RR)
    accumulated_SF = np.array(accumulated_SF)
    mean_SF = np.mean(accumulated_SF, axis=0)
    std_SF = np.std(accumulated_SF, axis=0)
    mean_RR = np.mean(accumulated_RR, axis=0)
    std_RR = np.std(accumulated_RR, axis=0)

    M_values /= 200


    plt.plot(M_values, mean_SF, color='#c1272c', label='SF', linewidth=2.0)
    plt.fill_between(M_values, mean_SF - std_SF, mean_SF + std_SF, color='#c1272c', alpha=0.2)

    plt.plot(M_values, mean_RR, color='#0070bb', label='RR', linewidth=2.0)
    plt.fill_between(M_values, mean_RR - std_RR, mean_RR + std_RR, color='#0070bb', alpha=0.2)


    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))


    plt.xlabel(r'$\overline{M}$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(rf'$\gamma={gamma}, \mu = {mut}$')
    plt.legend()
    plt.xlim(1,4)


def GEG_pew_frequency_continual(lambda1, lambda2, lambda3, selection_intensity, b):
    phi = 1/2 + selection_intensity * (- lambda2 * 1/6 - lambda3 * 1/12)
    omega = 1/2 + selection_intensity * ((b-1)/12 *lambda1 - lambda2 * (b+1)/12 - lambda3 * 1/12 )
    return phi,omega


def plot_M_giftExchangeGame(deg, g, mutation_rate, gamma, selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))

    colors = ['#c1272c', '#0070bb','orange','black']

    accumulated_phi_RR = np.zeros(151)
    accumulated_phi_SF = np.zeros(151)
    accumulated_omega_RR = np.zeros(151)
    accumulated_omega_SF = np.zeros(151)

    phi_SF_all = []
    omega_SF_all = []
    phi_RR_all = []
    omega_RR_all = []


    ite_number = ITE_NUMBER
    for index in range(1, ite_number+1):

        file_name = f'data_M_vs_lambda1_2_3/SC_RR_DB_200_degree{deg}_{index}_M_variation.txt'
        loaded = load_lambda_data(file_name, 1.0, mutation_rate, f"RR graph {index}")
        if loaded is not None:
            M_values_filtered, lambda1_filtered, lambda2_filtered, lambda3_filtered = loaded

            phi_values = []
            omega_values = []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                phi,omega = GEG_pew_frequency_continual(l1, l2, l3, selection_intensity, g)
                phi_values.append(phi)
                omega_values.append(omega)

            phi_RR_all.append(phi_values)
            omega_RR_all.append(omega_values)


            accumulated_phi_RR += phi_values
            accumulated_omega_RR += omega_values


        file_name = f'data_M_vs_lambda1_2_3/SC_SF_DB_200_degree{deg}_{index}_gamma1.0_M_variation.txt'
        loaded = load_lambda_data(file_name, gamma, mutation_rate, f"SF graph {index}")
        if loaded is not None:
            M_values_filtered_SF, lambda1_filtered, lambda2_filtered, lambda3_filtered = loaded

            phi_values_SF, omega_values_SF = [], []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                phi,omega = GEG_pew_frequency_continual(l1, l2, l3, selection_intensity, g)
                phi_values_SF.append(phi)
                omega_values_SF.append(omega)

            accumulated_phi_SF += phi_values_SF
            accumulated_omega_SF += omega_values_SF

            phi_SF_all.append(phi_values_SF)
            omega_SF_all.append(omega_values_SF)


    if len(phi_RR_all) == 0 or len(phi_SF_all) == 0:
        raise ValueError("No valid RR or SF data loaded for gift exchange game")
    accumulated_phi_RR /= len(phi_RR_all)
    accumulated_phi_SF /= len(phi_SF_all)
    accumulated_omega_RR /= len(omega_RR_all)
    accumulated_omega_SF /= len(omega_SF_all)

    phi_SF_all = np.array(phi_SF_all)
    omega_SF_all = np.array(omega_SF_all)
    phi_RR_all = np.array(phi_RR_all)
    omega_RR_all = np.array(omega_RR_all)


    error_margin_RR_phi = np.std(phi_RR_all, axis=0)
    error_margin_SF_phi = np.std(phi_SF_all, axis=0)
    error_margin_RR_omega = np.std(omega_RR_all, axis=0)
    error_margin_SF_omega = np.std(omega_SF_all, axis=0)


    M_values_filtered /= 200


    plt.fill_between(M_values_filtered, accumulated_phi_RR - error_margin_RR_phi, accumulated_phi_RR + error_margin_RR_phi,
                     color=colors[1], alpha=0.2)
    plt.fill_between(M_values_filtered, accumulated_omega_RR - error_margin_RR_omega, accumulated_omega_RR + error_margin_RR_omega,
                     color=colors[1], alpha=0.2)

    plt.fill_between(M_values_filtered, accumulated_phi_SF - error_margin_SF_phi, accumulated_phi_SF + error_margin_SF_phi,
                     color=colors[0], alpha=0.2)
    plt.fill_between(M_values_filtered, accumulated_omega_SF - error_margin_SF_omega, accumulated_omega_SF + error_margin_SF_omega,
                     color=colors[0], alpha=0.2)


    plt.plot(M_values_filtered, accumulated_phi_RR, label=rf'RR, $\langle \varphi \rangle$', color=colors[1], linewidth=2.0)
    plt.plot(M_values_filtered, accumulated_omega_RR, label=rf'RR, $\langle \omega \rangle$', color=colors[1], linewidth=2.0, linestyle='--')
    plt.plot(M_values_filtered, accumulated_phi_SF, label=rf'SF, $\langle \varphi \rangle$', color=colors[0], linewidth=2.0)
    plt.plot(M_values_filtered, accumulated_omega_SF, label=rf'SF, $\langle \omega \rangle$', color=colors[0], linewidth=2.0, linestyle='--')


    plt.xlim(1, 4)


    plt.xlabel(r'$\overline{M}$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$u={mutation_rate}$', fontsize = 14)
    plt.legend(loc='best', fontsize = 12)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))


def dictatorGame_pew_frequency_continual(lambda1, lambda2, lambda3, selection_intensity):
    p = 1/2 + selection_intensity * (- lambda2 * 1/6 - lambda3 * 1/12)
    return p


def plot_M_dictatorGame(deg, mutation_rate, gamma, selection_intensity=0.005):
    plt.rcParams['font.family'] = 'Arial'
    plt.rc('font', size=12.5)

    fig, ax = plt.subplots(figsize=(3.25, 3.25))

    colors = ['#c1272c', '#0070bb','orange','black']

    accumulated_phi_RR = np.zeros(151)
    accumulated_phi_SF = np.zeros(151)

    phi_SF_all = []
    phi_RR_all = []

    ite_number = ITE_NUMBER
    for index in range(1, ite_number+1):

        file_name = f'data_M_vs_lambda1_2_3/SC_RR_DB_200_degree{deg}_{index}_M_variation.txt'
        loaded = load_lambda_data(file_name, 1.0, mutation_rate, f"RR graph {index}")
        if loaded is not None:
            M_values_filtered, lambda1_filtered, lambda2_filtered, lambda3_filtered = loaded

            phi_values = []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                phi = dictatorGame_pew_frequency_continual(l1, l2, l3, selection_intensity)
                phi_values.append(phi)


            accumulated_phi_RR += phi_values
            phi_RR_all.append(phi_values)


        file_name = f'data_M_vs_lambda1_2_3/SC_SF_DB_200_degree{deg}_{index}_gamma1.0_M_variation.txt'
        loaded = load_lambda_data(file_name, gamma, mutation_rate, f"SF graph {index}")
        if loaded is not None:
            M_values_filtered_SF, lambda1_filtered, lambda2_filtered, lambda3_filtered = loaded

            phi_values_SF= []
            for l1, l2, l3 in zip(lambda1_filtered, lambda2_filtered, lambda3_filtered):
                phi = dictatorGame_pew_frequency_continual(l1, l2, l3, selection_intensity)
                phi_values_SF.append(phi)

            accumulated_phi_SF += phi_values_SF
            phi_SF_all.append(phi_values_SF)


    if len(phi_RR_all) == 0 or len(phi_SF_all) == 0:
        raise ValueError("No valid RR or SF data loaded for dictator game")
    accumulated_phi_RR /= len(phi_RR_all)
    accumulated_phi_SF /= len(phi_SF_all)


    phi_SF_all = np.array(phi_SF_all)
    phi_RR_all = np.array(phi_RR_all)


    error_margin_RR_phi = np.std(phi_RR_all, axis=0)
    error_margin_SF_phi = np.std(phi_SF_all, axis=0)


    M_values_filtered /= 200


    plt.fill_between(M_values_filtered, accumulated_phi_RR - error_margin_RR_phi, accumulated_phi_RR + error_margin_RR_phi,
                     color=colors[1], alpha=0.2)

    plt.fill_between(M_values_filtered, accumulated_phi_SF - error_margin_SF_phi, accumulated_phi_SF + error_margin_SF_phi,
                     color=colors[0], alpha=0.2)


    plt.plot(M_values_filtered, accumulated_phi_RR, label=rf'RR', color=colors[1], linewidth=2.0)
    plt.plot(M_values_filtered, accumulated_phi_SF, label=rf'SF', color=colors[0], linewidth=2.0)


    plt.xlim(1, 4)


    plt.xlabel(r'$\overline{M}$', fontsize = 14)
    plt.ylabel('Mean value', fontsize = 14)
    plt.title(fr'$u={mutation_rate}$', fontsize = 14)
    plt.legend(loc='best', fontsize = 12)

    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))


def panel_a():
    plot_M_donationGame(1.0, 0.01, 4)


def panel_b():
    plot_M_trustGame(4, 1.5, 0.01, 1.0, 0.005)


def panel_c():
    plot_M_ultimatumGame_discrete(4, 0.01, 1.0, 0.005, 6)


def panel_d():
    plot_M_stagHuntGame(1.0, 0.01, 4, 1.5, 1, delta=0.005)


def panel_e():
    plot_M_giftExchangeGame(4, 2, 0.01, 1.0, 0.005)


def panel_f():
    plot_M_dictatorGame(4, 0.01, 1.0, 0.005)


if __name__ == "__main__":
    output = Path("panels")
    output.mkdir(exist_ok=True)
    for plot in (panel_a, panel_b, panel_c, panel_d, panel_e, panel_f,):
        with plt.rc_context():
            plot()
            figures = plt.get_fignums()
            for number, figure in enumerate(figures, 1):
                suffix = f"_{number}" if len(figures) > 1 else ""
                plt.figure(figure).savefig(output / f"{plot.__name__}{suffix}.svg", bbox_inches="tight")
            plt.close("all")
