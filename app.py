import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

st.set_page_config(layout="centered")
st.title("Electric Field Visualizer")

option = st.selectbox("Choose field configuration:", [
    "Single Point Charge",
    "Two Positive Charges",
    "Dipole (Positive + Negative)",
    "Charged Rod"
])

k = 8.9875e9  # Coulomb's constant

# Common grid
x_range = np.arange(-5, 5, 0.2)
y_range = np.arange(-5, 5, 0.2)
X, Y = np.meshgrid(x_range, y_range)

def E_point(x, y, x_q, y_q, Q, k):
    dx = x - x_q
    dy = y - y_q
    r_squared = dx**2 + dy**2
    epsilon = 1e-20
    r_cubed = (r_squared + epsilon) * np.sqrt(r_squared + epsilon)
    Ex = k * Q * dx / r_cubed
    Ey = k * Q * dy / r_cubed
    return Ex, Ey

def E_tot(x, y, x_positions, y_positions, qi, k):
    Ex, Ey = 0.0, 0.0
    epsilon = 1e-20  # avoid division by zero
    for xi, yi in zip(x_positions, y_positions):
        dx = x - xi
        dy = y - yi
        r_squared = dx**2 + dy**2 + epsilon
        r_cubed = r_squared * np.sqrt(r_squared)
        Ex += k * qi * dx / r_cubed
        Ey += k * qi * dy / r_cubed
    return Ex, Ey

if option == "Single Point Charge":
    Q = 1e-6
    x_q, y_q = 0, 0
    Ex_tot, Ey_tot = E_point(X, Y, x_q, y_q, Q, k)
    magnitude = np.sqrt(Ex_tot**2 + Ey_tot**2)
    Ex_norm = Ex_tot / magnitude
    Ey_norm = Ey_tot / magnitude
    vmin = np.percentile(magnitude, 5)
    vmax = np.percentile(magnitude, 95)

    fig, ax = plt.subplots(figsize=(10, 8))
    quiv = ax.quiver(X, Y, Ex_norm, Ey_norm, magnitude, cmap='inferno_r',
                     norm=LogNorm(vmin=vmin, vmax=vmax), scale=40, width=0.002)
    ax.scatter(x_q, y_q, color='red', s=100, label='Point Charge')
    cbar = fig.colorbar(quiv, ax=ax, label='|E| (V/m)')
    ticks = np.logspace(np.log10(vmin), np.log10(vmax), num=7)
    cbar.set_ticks(ticks)
    cbar.ax.set_yticklabels([f"{t:.2e}" for t in ticks])
    ax.set_title("Electric Field of a Single Point Charge")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True)
    ax.set_aspect('equal')
    ax.legend()
    st.pyplot(fig)

elif option == "Two Positive Charges":
    Q1 = Q2 = 1e-6
    x_q1, y_q1 = -2, 0
    x_q2, y_q2 = 2, 0
    Ex1, Ey1 = E_point(X, Y, x_q1, y_q1, Q1, k)
    Ex2, Ey2 = E_point(X, Y, x_q2, y_q2, Q2, k)
    Ex_tot = Ex1 + Ex2
    Ey_tot = Ey1 + Ey2
    magnitude = np.sqrt(Ex_tot**2 + Ey_tot**2)
    Ex_norm = Ex_tot / magnitude
    Ey_norm = Ey_tot / magnitude
    vmin = np.percentile(magnitude, 5)
    vmax = np.percentile(magnitude, 95)

    fig, ax = plt.subplots(figsize=(10, 8))
    quiv = ax.quiver(X, Y, Ex_norm, Ey_norm, magnitude, cmap='inferno_r',
                     norm=LogNorm(vmin=vmin, vmax=vmax), scale=40, width=0.002)
    ax.scatter([x_q1, x_q2], [y_q1, y_q2], color='red', s=100, label='Positive Point Charges')
    cbar = fig.colorbar(quiv, ax=ax, label='|E| (V/m)')
    ticks = np.logspace(np.log10(vmin), np.log10(vmax), num=7)
    cbar.set_ticks(ticks)
    cbar.ax.set_yticklabels([f"{t:.2e}" for t in ticks])
    ax.set_title("Electric Field of Two Positive Point Charges")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True)
    ax.set_aspect('equal')
    ax.legend()
    st.pyplot(fig)

elif option == "Dipole (Positive + Negative)":
    Q1 = 1e-6
    Q2 = -1e-6
    x_q1, y_q1 = -2, 0
    x_q2, y_q2 = 2, 0
    Ex1, Ey1 = E_point(X, Y, x_q1, y_q1, Q1, k)
    Ex2, Ey2 = E_point(X, Y, x_q2, y_q2, Q2, k)
    Ex_tot = Ex1 + Ex2
    Ey_tot = Ey1 + Ey2
    magnitude = np.sqrt(Ex_tot**2 + Ey_tot**2)
    Ex_norm = Ex_tot / magnitude
    Ey_norm = Ey_tot / magnitude
    vmin = np.percentile(magnitude, 5)
    vmax = np.percentile(magnitude, 95)

    fig, ax = plt.subplots(figsize=(10, 8))
    quiv = ax.quiver(X, Y, Ex_norm, Ey_norm, magnitude, cmap='inferno_r',
                     norm=LogNorm(vmin=vmin, vmax=vmax), scale=40, width=0.002)
    ax.scatter([x_q1], [y_q1], color='red', s=100, label='Positive Charge')
    ax.scatter([x_q2], [y_q2], color='blue', s=100, label='Negative Charge')
    cbar = fig.colorbar(quiv, ax=ax, label='|E| (V/m)')
    ticks = np.logspace(np.log10(vmin), np.log10(vmax), num=7)
    cbar.set_ticks(ticks)
    cbar.ax.set_yticklabels([f"{t:.2e}" for t in ticks])
    ax.set_title("Electric Field of a Dipole (Positive + Negative)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True)
    ax.set_aspect('equal')
    ax.legend()
    st.pyplot(fig)

elif option == "Charged Rod":
    Q = 1e-6
    N = 100
    q = Q / N
    x0, xe = 0, 5
    y0, ye = 0, 2
    x_positions = np.linspace(x0, xe, N)
    y_positions = np.linspace(y0, ye, N)

    x_range = np.arange(-2, 8, 0.2)
    y_range = np.arange(-2, 4, 0.2)
    X, Y = np.meshgrid(x_range, y_range)
    Ex_tot = np.zeros_like(X)
    Ey_tot = np.zeros_like(Y)

    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Ex_tot[i, j], Ey_tot[i, j] = E_tot(X[i, j], Y[i, j], x_positions, y_positions, q, k)

    magnitude = np.sqrt(Ex_tot**2 + Ey_tot**2)
    Ex_norm = Ex_tot / magnitude
    Ey_norm = Ey_tot / magnitude
    vmin = np.percentile(magnitude, 5)
    vmax = np.percentile(magnitude, 95)

    fig, ax = plt.subplots(figsize=(10, 8))
    quiv = ax.quiver(X, Y, Ex_norm, Ey_norm, magnitude, cmap='inferno_r',
                     norm=LogNorm(vmin=vmin, vmax=vmax), scale=40, width=0.002)
    ax.plot(x_positions, y_positions, color='red', label='Charged Rod')
    cbar = fig.colorbar(quiv, ax=ax, label='|E| (V/m)')
    ticks = np.logspace(np.log10(vmin), np.log10(vmax), num=7)
    cbar.set_ticks(ticks)
    cbar.ax.set_yticklabels([f"{t:.2e}" for t in ticks])
    ax.set_title("Electric Field Vector Field")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True)
    ax.set_aspect('equal')
    ax.legend()
    st.pyplot(fig)
