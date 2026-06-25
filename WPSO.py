import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from geomdl import BSpline
import pandas as pd
import ALLNET
import torch
import PySimpleGUI as sg
import time

model = ALLNET.YCNN()
model.load_state_dict(torch.load("NURBS_CNN20_RCS_WRJ_ALL2.pth"))

def pso(objective_func, num_particles, num_dimensions, bounds, max_iterations, inertia_weight, cognitive_weight,
        social_weight):
    particles = np.random.uniform(0, 1, (num_particles, num_dimensions))
    velocities = np.zeros((num_particles, num_dimensions))
    velocities = np.random.uniform(-0.5, 0.5, (num_particles, num_dimensions))
    global_best_position = None
    global_best_fitness = float('inf')
    fitness_curve = []
    for i_ in range(max_iterations):
        fitness_values = [objective_func(particle) for particle in particles]
        for i in range(num_particles):
            if fitness_values[i] < global_best_fitness:
                global_best_fitness = fitness_values[i]
                global_best_position = particles[i].copy()
                weiz=i+i_*num_particles+1
        for i in range(num_particles):
            velocities[i] = (inertia_weight * velocities[i]
                             + cognitive_weight * np.random.rand() * (particles[i] - particles[i])
                             + social_weight * np.random.rand() * (global_best_position - particles[i]))
            velocities[i] = np.clip(velocities[i], -0.5, 0.5)
            particles[i] += velocities[i]
            particles[i] = np.clip(particles[i], 0, 1)
        fitness_curve.append(global_best_fitness)
    return global_best_position, fitness_curve, weiz

def objective_func(x):
    for i in range(1):
        PAR = x
        PAR = np.insert(PAR, 0, 0)
        P1 = [0, PAR[1] * (np.sqrt(3) - 1) + 1,np.sqrt(4 - (PAR[1] * (np.sqrt(3) - 1) + 1) * (PAR[1] * (np.sqrt(3) - 1) + 1)), 0]
        R1 = PAR[2] * 0.1 + 0.05
        P2 = [R1 * PAR[3] + P1[1] - R1,abs(-np.sqrt(R1 * R1 - ((R1 * PAR[3] + P1[1] - R1) - P1[1]) * ((R1 * PAR[3] + P1[1] - R1) - P1[1])) + P1[2]), 0]
        P3 = [0, P1[1] - P1[2] / P1[1] * (np.sqrt((PAR[4] * 0.2 + 0.3) * (PAR[4] * 0.2 + 0.3) / ((P1[2] / P1[1]) * (P1[2] / P1[1]) + 1))),P1[2] + np.sqrt((PAR[4] * 0.2 + 0.3) * (PAR[4] * 0.2 + 0.3) / ((P1[2] / P1[1]) * (P1[2] / P1[1]) + 1)), 0]
        R2 = PAR[5] * 0.1 + 0.05
        P4 = [0, R2 * PAR[44] + P3[1] - R2,abs(-np.sqrt(R2 * R2 - ((R2 * PAR[44] + P3[1] - R2) - P3[1]) * ((R2 * PAR[44] + P3[1] - R2) - P3[1])) +P3[2]), 0]
        P5 = [P3[1] * 0.08 / 1.057 * PAR[45] + P3[1] * 0.522 / 1.057, PAR[46] * (P4[2] - (P3[2] - P1[2] / P1[1] * (P3[1] - (P3[1] * 0.08 / 1.057 * PAR[45] + P3[1] * 0.522 / 1.057)))) + (P3[2] - P1[2] / P1[1] * (P3[1] - (P3[1] * 0.08 / 1.057 * PAR[45] + P3[1] * 0.522 / 1.057))),0]
        P6 = [0, P3[2] * 0.2 / 1.648 * PAR[6] + P3[2] * 1.35 / 1.648, 0]
        P7 = [P1[1] * 0.08 / 1.342 * PAR[7] + P1[1] * 0.139 / 1.342,P1[2] * 0.1 / 1.369 * PAR[8] + P1[2] * 0.16 / 1.369, PAR[9] * 0.02 + 0.04]
        P8 = [P1[1] * 0.08 / 1.342 * PAR[10] + P1[1] * 0.526 / 1.342,P1[2] * 0.1 / 1.369 * PAR[11] + P1[2] * 0.56 / 1.369, PAR[12] * 0.02 + 0.09]
        P9 = [P1[1] * 0.08 / 1.342 * PAR[13] + P1[1] * 0.713 / 1.342,P1[2] * 0.1 / 1.369 * PAR[14] + P1[2] * 0.824 / 1.369, PAR[15] * 0.02 + 0.09]
        P10 = [P1[1] * 0.08 / 1.342 * PAR[16] + P1[1] * 0.613 / 1.342,P1[2] * 0.1 / 1.369 * PAR[17] + P1[2] * 1.046 / 1.369, PAR[18] * 0.02 + 0.04]
        P11 = [P1[1] * 0.08 / 1.342 * PAR[19] + P1[1] * 0.049 / 1.342,P1[2] * 0.1 / 1.369 * PAR[20] + P1[2] * 0.092 / 1.369, PAR[21] * 0.02 + 0.03]
        P12 = [P1[1] * 0.08 / 1.342 * PAR[22] + P1[1] * 0.125 / 1.342,P1[2] * 0.1 / 1.369 * PAR[23] + P1[2] * 0.340 / 1.369, PAR[24] * 0.02 + 0.09]
        P13 = [P1[1] * 0.08 / 1.342 * PAR[25] + P1[1] * 0.331 / 1.342,P1[2] * 0.1 / 1.369 * PAR[26] + P1[2] * 0.691 / 1.369, PAR[27] * 0.02 + 0.10]
        P14 = [P1[1] * 0.08 / 1.342 * PAR[28] + P1[1] * 0.331 / 1.342,P1[2] * 0.1 / 1.369 * PAR[29] + P1[2] * 0.958 / 1.369, PAR[30] * 0.02 + 0.15]
        P15 = [P1[1] * 0.08 / 1.342 * PAR[31] + P1[1] * 0.221 / 1.342,P1[2] * 0.1 / 1.369 * PAR[32] + P1[2] * 1.158 / 1.369, PAR[33] * 0.02 + 0.04]
        P16 = [0, P1[2] * 0.1 / 1.369 * PAR[34] + P1[2] * 0.018 / 1.369, PAR[35] * 0.03 + 0.03]
        P17 = [0, P1[2] * 0.1 / 1.369 * PAR[36] + P1[2] * 0.282 / 1.369, PAR[37] * 0.08 + 0.09]
        P18 = [0, P1[2] * 0.1 / 1.369 * PAR[38] + P1[2] * 0.589 / 1.369, PAR[39] * 0.08 + 0.15]
        P19 = [0, P1[2] * 0.1 / 1.369 * PAR[40] + P1[2] * 0.915 / 1.369, PAR[41] * 0.08 + 0.15]
        P20 = [0, P1[2] * 0.1 / 1.369 * PAR[42] + P1[2] * 1.159 / 1.369, PAR[43] * 0.02 + 0.04]
        control_points = [[(0, 0, 0), P2, P1[1:], P3[1:], P4[1:], P5, P6],
                          [(0, 0, 0), P7, P8, P9, P10, P5, P6],
                          [(0, 0, 0), P11, P12, P13, P14, P15, P6],
                          [(0, 0, 0), P16, P17, P18, P19, P20, P6],
                          [(0, 0, 0), (-P11[0], P11[1], P11[2]), (-P12[0], P12[1], P12[2]), (-P13[0], P13[1], P13[2]),
                           (-P14[0], P14[1], P14[2]), (-P15[0], P15[1], P15[2]), P6],
                          [(0, 0, 0), (-P7[0], P7[1], P7[2]), (-P8[0], P8[1], P8[2]), (-P9[0], P9[1], P9[2]),
                           (-P10[0], P10[1], P10[2]), (-P5[0], P5[1], P5[2]), P6],
                          [(0, 0, 0), (-P2[0], P2[1], P2[2]), (-P1[1], P1[2], P1[3]), (-P3[1], P3[2], P3[3]),
                           (-P4[1], P4[2], P4[3]), (-P5[0], P5[1], P5[2]), P6]]
        degree_u = 3
        knots_u = [0, 0, 0, 0, 0.25, 0.5, 0.75, 1, 1, 1, 1]
        degree_v = 3
        knots_v =  [0, 0, 0, 0, 0.25, 0.5, 0.75, 1, 1, 1, 1]
        surf = BSpline.Surface()
        surf.degree_u = degree_u
        surf.degree_v = degree_v
        surf.ctrlpts2d = control_points
        surf.knotvector_u = knots_u
        surf.knotvector_v = knots_v
        surf.evaluate()
        surf.delta = 0.01
        surf_points = np.array(surf.evalpts)
        surf_pointsx=surf_points[:,  0].reshape((100,100))
        surf_pointsy=surf_points[:,  1].reshape((100,100))
        surf_pointsz=surf_points[:,  2].reshape((100,100))
        x1 = np.stack((surf_pointsx, surf_pointsy, surf_pointsz))
        x1 = np.expand_dims(x1, axis=0)
        x1 = torch.from_numpy(x1).float()
        out = model(x1)
        out = out[0].detach().numpy()
        print(out[0,0])
    return out[0,0]

objective_func(np.random.rand(46))
num_particles = 200
num_dimensions = 46
bounds = [(0, 1)] * num_dimensions
max_iterations = 20
inertia_weight = 0.8
cognitive_weight = 0.5
social_weight = 0.5

print("开始PSO优化...")
start_time = time.time()
best_solution, curve, weiz = pso(objective_func, num_particles, num_dimensions, bounds, max_iterations, inertia_weight, cognitive_weight, social_weight)
end_time = time.time()
total_time = end_time - start_time
average_time = total_time / max_iterations
print("Best solution:", best_solution)
print("Best fitness:", objective_func(best_solution))
print("Best solution:", curve[max_iterations-1])
print("Best solution position:", weiz)
print(f"总优化时间: {total_time:.2f} 秒")
print(f"平均每次迭代时间: {average_time:.4f} 秒")
print("Best solution:", best_solution)
print("Best fitness:", objective_func(best_solution))
print("Best solution:", curve[max_iterations-1])
print("Best solution position:", weiz)
plt.plot(range(max_iterations), curve)
plt.xlabel('Iteration')
plt.ylabel('Fitness')
plt.title('Optimization Process')
plt.show()