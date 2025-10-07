"""
Author and programmer: 
Mr. Arnut Sutha
Center of Excellence in Applied Mechanics and Structures, Department of Civil 
Engineering, Chulalongkorn University, 10330 Bangkok, Thailand
e-mail:       mynut2009@gmail.com
Researchgate: https://www.researchgate.net/profile/Arnut_Sutha
"""
"""This is an OpenSeesPy simulation of a moment resisting frame subjected to 
seismic excitation. The model was introduced by C. Kolay & J. M. Ricles in 
their paper entitled Assessment of explicit and semi-explicit classes of 
model-based algorithms for direct integration in structural dynamics. 
The beams and columns of the MRF are modeled using dispBeamColumn fiber elements. 
The gravity load resisting system associated with the MRF is modeled using
a lean-on column composed of linear elastic beam-column elements with 2nd Order 
 effects"""
# import eSEESminiPy
import numpy as np
import openseespy.opensees as ops
import time
import pandas as pd
start = time.time()

def Frame_1bay_2story_probabilistic(A,E_0_c, E_0_b, F_y_c, F_y_b, eta_c, eta_b, P1, P2,dd):
    # E_0_c = 2e8  # Elastic modulus of column
    # E_0_b = 2e8  # Elastic modulus of beam
    # F_y_c = 345000  # Yield stress of column
    # F_y_b = 345000  # Yield stress of beam
    # eta_c = 0.01  # Hardening ratio of column
    # eta_b = 0.01  # Hardening ratio of beam
    # P1 = 500  # Gravity load at external frame connections (kN)
    # P2 = 500  # Gravity load at external frame connections (kN)
    # Define units
    m = 1.0               
    KN = 1.0              
    sec = 1.0             
    inch = 0.0254 * m       
    kg = KN * (sec ** 2) / m    
    g = 9.81 * (m / sec ** 2)   
    
    # Load 1994 Northridge earthquake ground motion record
    dt = 0.01 * sec
    try:
        northridge = np.loadtxt('RSN960_NORTHR_LOS270.AT2', skiprows=4).flatten()
        northridge = np.column_stack((np.arange(0, len(northridge) * dt, dt),
                                      northridge * 3 * g))
    except Exception as e:
        print(f"Error loading ground motion file: {e}")
        northridge = None
    
    # Model Definition
    ops.wipe()
    ops.model('basic', '-ndm', 2, '-ndf', 3)
    
    # Node Coordinates
    node_coords = np.array([[0,0],[6,0],
                            [0,1],[6,1],
                            [0,2],[6,2],
                            [0,2.5],[6,2.5],
                            [0,3],[0.5,3],[1,3],[3,3],[5,3],[5.5,3],[6,3],
                            [0,3.5],[6,3.5],
                            [0,4],[6,4],
                            [0,5],[6,5],
                            [0,5.5],[6,5.5],
                            [0,6],[0.5,6],[1,6],[3,6],[5,6],[5.5,6],[6,6]
                           ], dtype=np.float64) * m

    # Element Connectivity
    connectivity = [[1, 3], [3, 5], [5, 7], [7, 9],
                    [9, 10], [10, 11], [11, 12], [12, 13],
                    [13, 14], [14, 15], [15, 8], [8, 6],
                    [6, 4], [4, 2], [9, 16], [16, 18],
                    [18, 20], [20, 22], [22, 24], [24, 25],
                    [25, 26], [26, 27], [27, 28], [28, 29],
                    [29, 30], [30, 23], [23, 21], [21, 19],
                    [19, 17], [17, 15]]
    
    # Element classification
    nel = len(connectivity)
    all_the_beams = list(range(5, 11)) + list(range(20, 26))
    all_the_cols = list(np.setdiff1d(np.arange(1, nel + 1), all_the_beams))

    # Define the given dimensions in inches
    # # Load the provided Excel file
    file_path = r"Table_Steel_W14_W25.xlsx"
    xls = pd.ExcelFile(file_path)
    df = pd.read_excel(xls, sheet_name='Sheet1')
    df.columns = df.columns.str.strip()
    # inch = 1
    beam_section = df.iloc[int(A[0]) - 1]
    column_section = df.iloc[int(A[1]) - 1]
    # print("beam_section: ", beam_section)
    # print("column_section: ", column_section)
    #%%    
    sections = {
        'W_beam':  {'d': beam_section['d (in)'] * inch,
                    'tw': beam_section['tw (in)'] * inch,
                    'bf': beam_section['bf (in)'] * inch,
                    'tf': beam_section['tf (in)'] * inch,
                    'A': beam_section['Area (in2)'] * (inch ** 2),
                    'I1': beam_section['Ixx (in4)'] * (inch ** 4),
                    'I2': beam_section['Iyy (in4)'] * (inch ** 4) },
        'W_colunm': {'d': column_section['d (in)'] * inch,
                    'tw': column_section['tw (in)'] * inch,
                    'bf': column_section['bf (in)'] * inch,
                    'tf': column_section['tf (in)'] * inch,
                    'A': column_section['Area (in2)'] * (inch ** 2),
                    'I1': column_section['Ixx (in4)'] * (inch ** 4),
                    'I2': column_section['Iyy (in4)'] * (inch ** 4) }
               }
        
    # Leaning columns section properties
    leaning_col = {'A':(9.76e-2)*m**2,
                   'I1':(7.125e-4)*m**4}

    # Material properties

    rho = 7850*(kg/m**3)       # mass density
    
    # Define Materials
    # Nodal loads and Masses
    lumped_mass = 50.97*kg     # seismic floor mass
    P_1 = P1#500*KN               # Nodal loads
    
    # Adding nodes to the domain
    ## Main Nodes
    [ops.node(n+1,*node_coords[n])
     for n in range(len(node_coords))];
    ## Fictitious Nodes (Leaning columns)
    ops.node(100,*[7.0, 0.0])                                # @ Base
    ops.node(101,*[7.0, 3.0],
             '-mass', *[lumped_mass, 0.00001, 0.00001])      # @ Story 1
    ops.node(102,*[7.0, 6.0],
             '-mass', *[lumped_mass, 0.00001, 0.00001])      # @ Story 2 (roof)
    
    # Material
    # -> uniaxial bilinear steel material with kinematic hardening
    ops.uniaxialMaterial('Steel01', 1, F_y_b, E_0_b, eta_b)   
    ops.uniaxialMaterial('Steel01', 2, F_y_c, E_0_c, eta_c) 
    
    # Define Sections
    # Beams
    ops.section('WFSection2d', 1, 1, 
                sections['W_beam']['d'],
                sections['W_beam']['tw'],
                sections['W_beam']['bf'],
                sections['W_beam']['tf'], 10, 3)
    # Columns
    ops.section('WFSection2d', 2, 2, 
                sections['W_colunm']['d'],
                sections['W_colunm']['tw'],
                sections['W_colunm']['bf'],
                sections['W_colunm']['tf'], 10, 3)
       
    # Boundary Conditions
    ops.fix(1, 1, 1, 0)
    ops.fix(2, 1, 1, 0)
    ops.fix(100, 1, 1, 0)
    ops.equalDOF(12, 101, 1)
    ops.equalDOF(27, 102, 1)

    # Geometric Transformations & Integration
    ops.geomTransf('Linear', 1)
    ops.geomTransf('PDelta', 2)
    ops.beamIntegration('Lobatto', 1, 1, 5)
    ops.beamIntegration('Lobatto', 2, 2, 5)

    # Adding Elements
    for e in all_the_beams:
        ops.element('dispBeamColumn', e, *connectivity[e - 1], 1, 1, '-cMass', rho * sections['W_beam']['A'])

    for e in map(int, all_the_cols):
        ops.element('dispBeamColumn', e, *connectivity[e - 1], 1, 2, '-cMass', rho * sections['W_colunm']['A'])

    ops.element('elasticBeamColumn', nel + 1, 100, 101, leaning_col['A'], E_0_c, leaning_col['I1'], 2)
    ops.element('elasticBeamColumn', nel + 2, 101, 102, leaning_col['A'], E_0_c, leaning_col['I1'], 2)

    # Rayleigh Damping
    # omega = np.sqrt(ops.eigen('-fullGenLapack', 2))
    omega = np.sqrt(ops.eigen(2))  # ใช้ Eigen solver เริ่มต้น
    #print('Two first periods are:', 2*np.pi/omega)
    a_m, b_k = 2 * ((omega[0] * omega[1]) / (omega[1] ** 2 - omega[0] ** 2)) * \
               (np.array([[omega[1], -omega[0]], [-1 / omega[1], 1 / omega[0]]]) @ np.array([dd, dd]))
    ops.rayleigh(a_m, 0, b_k, 0)

    # Time Series
    ops.timeSeries('Linear', 1)                    # For gravitional loads
    
    # Load Pattern
    ops.pattern('Plain', 1, 1)
    ops.load(101, *[0.0, -P1, 0.0])
    ops.load(102, *[0.0, -P2, 0.0])
    
    # Settings
    ops.constraints('Transformation')
    ops.numberer('RCM')
    ops.system('ProfileSPD')
    ops.test('NormUnbalance', 0.000001, 100)
    ops.algorithm('Newton')
    ops.integrator('LoadControl', 0.1)
    ops.analysis('Static')
    
    # Perform static analysis
    ops.analyze(10)
    
    # Set time to zero
    ops.loadConst('-time', 0.0)
    ops.wipeAnalysis()
    
    # Time Series
    ops.timeSeries('Path', 2, '-dt', dt,           # For EQ 
                   '-values', *northridge[:,1],
                   '-time', *northridge[:,0])
    
    # Load Pattern
    ops.pattern('UniformExcitation', 2, 1, '-accel', 2)
                
    # Settings
    ops.constraints('Plain')
    ops.numberer('RCM')
    ops.system('ProfileSPD')
    ops.test('NormUnbalance', 0.0000001, 100)
    ops.algorithm('Newton')
    ops.integrator('Newmark', 0.5, 0.25)
    ops.analysis('Transient')
    
    # Record some responses to plot
    time_lst =[]     # list to hold time stations for plotting
    d_lst = []      # list to hold roof displacments
    for i in range(len(northridge)):
        ops.analyze(1, dt)
        time_lst.append(ops.getTime())
        d_lst.append(ops.nodeDisp(27,1))  
        
    max_disp=max(abs(np.array(d_lst)))
    return max_disp  # Return Maximum Displacement
    