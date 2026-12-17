'''
Deciding whether to carry an umbrella based on weather conditions

x1 : Cloud Cover (0.0 = clear sky, 1.0 = dark overcast)
x2 : Wind Speed (0.0 = calm, 1.0 = very windy)

'''
import numpy as np

X = np.array([
    [0.2, 0.2],  # Pair 1: No
    [0.5, 0.4],  # Pair 2: No
    [0.8, 0.7],  # Pair 3: Yes
])
labels = np.array([0, 0, 1])  # 0 = No umbrella, 1 = Yes umbrella
w = np.array([2.0, 1.0])



#--------------------
X_new = np.array([
    [0.1, 0.3],  # New 1: Clear sky, light wind -> expect NO (0)
    [0.6, 0.5],  # New 2: Moderate clouds + breeze -> expect NO (0)
    [0.7, 0.6],  # New 3: Fairly cloudy + breezy -> expect YES (1)
    [0.9, 0.8],  # New 4: Heavy clouds + strong wind -> expect YES (1)
])