import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.stats import gamma, weibull_min
import warnings
warnings.filterwarnings('ignore')

class BearingDatasetGenerator:
    """
    Générateur de dataset synthétique pour roulements basé sur approche hybride
    (physique + statistique) selon la méthodologie décrite.
    """
    
    def __init__(self, 
                 fs=1000,           # Fréquence d'échantillonnage (Hz)
                 duration=200,      # Durée totale de vie (heures)
                 dt=0.05,           # Pas temporel d'échantillonnage (heures)
                 f_rotation=25,     # Fréquence de rotation (Hz)
                 n_bearings=10):    # Nombre de roulements à simuler
        
        self.fs = fs
        self.duration = duration
        self.dt = dt
        self.f_rotation = f_rotation
        self.n_bearings = n_bearings
        
        # Fréquences caractéristiques des défauts (multiples de f_rotation)
        self.f_bpfo = 3.5 * f_rotation  # Ball Pass Frequency Outer race
        self.f_bpfi = 5.5 * f_rotation  # Ball Pass Frequency Inner race
        self.f_bsf = 2.0 * f_rotation   # Ball Spin Frequency
        self.f_ftf = 0.4 * f_rotation   # Fundamental Train Frequency
        
        # Paramètres de dégradation
        self.D_crit = 100  # Seuil critique de dégradation
        
    def generate_vibration_signal(self, t, D_t, noise_level=0.1):
        """
        Génère un signal vibratoire réaliste avec composantes harmoniques et impulsions.
        
        Paramètres:
        - t: temps (en secondes pour la génération du signal)
        - D_t: niveau de dégradation actuel
        - noise_level: niveau de bruit gaussien
        """
        # Composante harmonique de base (rotation)
        A0 = 1.0
        harmonic = A0 * np.sin(2 * np.pi * self.f_rotation * t)
        
        # Bruit blanc gaussien
        noise = noise_level * np.random.randn(len(t))
        
        # Terme d'amplification lié à la dégradation
        alpha_t = (D_t / self.D_crit) ** 2  # Croissance non-linéaire
        defect_component = alpha_t * np.sin(2 * np.pi * self.f_bpfo * t)
        
        # Composante impulsionnelle (chocs en fin de vie)
        impulses = np.zeros_like(t)
        if D_t > 0.7 * self.D_crit:  # Apparition des chocs à 70% de dégradation
            n_impulses = int(10 * (D_t / self.D_crit))
            impulse_times = np.random.choice(len(t), size=min(n_impulses, len(t)//10), replace=False)
            impulses[impulse_times] = alpha_t * np.random.exponential(5, size=len(impulse_times))
        
        # Signal complet
        vibration = harmonic + noise + defect_component + impulses
        
        return vibration
    
    def calculate_rms(self, signal):
        """Calcule le RMS (Root Mean Square) du signal"""
        return np.sqrt(np.mean(signal**2))
    
    def calculate_kurtosis(self, signal):
        """Calcule le kurtosis du signal"""
        mean = np.mean(signal)
        std = np.std(signal)
        if std == 0:
            return 3.0
        return np.mean(((signal - mean) / std) ** 4)
    
    def simulate_degradation(self, n_steps, mu=0.5, sigma=0.15):
        """
        Simule la dégradation par processus de Wiener avec dérive.
        
        Paramètres:
        - n_steps: nombre de pas temporels
        - mu: vitesse moyenne de dégradation
        - sigma: écart-type du processus brownien
        """
        # Processus de Wiener: D(t) = mu*t + sigma*W(t)
        t = np.arange(n_steps) * self.dt
        
        # Mouvement brownien
        dW = np.random.randn(n_steps) * np.sqrt(self.dt)
        W = np.cumsum(dW)
        
        # Dégradation
        D = mu * t + sigma * W
        
        # Contrainte: 0 <= D(t) <= D_crit
        D = np.clip(D, 0, self.D_crit)
        
        # Forcer la monotonie (dégradation ne peut pas diminuer)
        for i in range(1, len(D)):
            if D[i] < D[i-1]:
                D[i] = D[i-1]
        
        return D
    
    def simulate_temperature(self, D, T0=50, k1=0.3):
        """
        Simule la température en fonction de la dégradation.
        
        Paramètres:
        - D: vecteur de dégradation
        - T0: température initiale (°C)
        - k1: coefficient de couplage dégradation-température
        """
        n_steps = len(D)
        epsilon_T = np.random.randn(n_steps) * 2.0  # Bruit thermique
        
        T = T0 + k1 * D + epsilon_T
        
        # Échauffement rapide en pré-défaillance
        for i in range(n_steps):
            if D[i] > 0.8 * self.D_crit:
                T[i] += 10 * ((D[i] - 0.8 * self.D_crit) / (0.2 * self.D_crit))
        
        return T
    
    def simulate_load(self, n_steps, load_type='constant', C0=1000):
        """
        Simule la charge appliquée.
        
        Paramètres:
        - n_steps: nombre de pas temporels
        - load_type: 'constant', 'fluctuating', 'increasing'
        - C0: charge nominale (N)
        """
        if load_type == 'constant':
            C = C0 * np.ones(n_steps) + np.random.randn(n_steps) * 50
        
        elif load_type == 'fluctuating':
            # Bruit coloré (variation lente)
            b, a = signal.butter(2, 0.05)
            noise = signal.filtfilt(b, a, np.random.randn(n_steps))
            C = C0 + 200 * noise
        
        elif load_type == 'increasing':
            # Charge croissante (stress test)
            t = np.linspace(0, 1, n_steps)
            C = C0 * (1 + 0.5 * t) + np.random.randn(n_steps) * 50
        
        else:
            C = C0 * np.ones(n_steps)
        
        return np.abs(C)  # Charge toujours positive
    
    def calculate_health_state(self, D):
        """Calcule l'état de santé normalisé: HS(t) = 1 - D(t)/D_crit"""
        return 1 - (D / self.D_crit)
    
    def calculate_rul(self, D, t):
        """
        Calcule le RUL (Remaining Useful Life).
        
        Paramètres:
        - D: vecteur de dégradation
        - t: vecteur temps
        """
        # Trouver l'instant de défaillance (D = D_crit)
        fail_idx = np.where(D >= self.D_crit)[0]
        
        if len(fail_idx) > 0:
            t_fail = t[fail_idx[0]]
        else:
            t_fail = t[-1]  # Si pas de défaillance, utiliser la fin
        
        RUL = t_fail - t
        RUL = np.clip(RUL, 0, None)  # RUL >= 0
        
        return RUL
    
    def generate_single_bearing(self, bearing_id=1, load_type='constant'):
        """
        Génère les données complètes pour un seul roulement.
        """
        print(f"Génération du roulement #{bearing_id}...")
        
        # Nombre de pas temporels
        n_steps = int(self.duration / self.dt)
        t_hours = np.arange(n_steps) * self.dt
        
        # Variabilité inter-essais
        mu = np.random.uniform(0.4, 0.8)
        sigma = np.random.uniform(0.1, 0.2)
        
        # 1. Simulation de la dégradation
        D = self.simulate_degradation(n_steps, mu, sigma)
        
        # 2. Calcul des états de santé et RUL
        HS = self.calculate_health_state(D)
        RUL = self.calculate_rul(D, t_hours)
        
        # 3. Simulation température et charge
        T = self.simulate_temperature(D)
        C = self.simulate_load(n_steps, load_type=load_type)
        
        # 4. Calcul des indicateurs vibratoires (RMS et Kurtosis)
        RMS_values = []
        Kurtosis_values = []
        
        for i in range(n_steps):
            # Générer un signal vibratoire de 1 seconde
            t_vib = np.linspace(0, 1, self.fs)
            vib_signal = self.generate_vibration_signal(t_vib, D[i])
            
            # Calculer RMS et Kurtosis
            rms = self.calculate_rms(vib_signal)
            kurt = self.calculate_kurtosis(vib_signal)
            
            RMS_values.append(rms)
            Kurtosis_values.append(kurt)
        
        RMS_values = np.array(RMS_values)
        Kurtosis_values = np.array(Kurtosis_values)
        
        # 5. Construction du DataFrame
        data = {
            'bearing_id': bearing_id,
            'timestamp': t_hours,
            'RMS': RMS_values,
            'Kurtosis': Kurtosis_values,
            'Temperature': T,
            'Load': C,
            'Degradation': D,
            'Health_State': HS,
            'RUL': RUL
        }
        
        df = pd.DataFrame(data)
        
        return df
    
    def generate_dataset(self, load_types=None):
        """
        Génère le dataset complet pour tous les roulements.
        
        Paramètres:
        - load_types: liste des types de charge (si None, aléatoire)
        """
        if load_types is None:
            load_types = np.random.choice(['constant', 'fluctuating', 'increasing'], 
                                         size=self.n_bearings)
        
        all_data = []
        
        for i in range(self.n_bearings):
            df = self.generate_single_bearing(
                bearing_id=i+1, 
                load_type=load_types[i] if i < len(load_types) else 'constant'
            )
            all_data.append(df)
        
        # Concaténer tous les roulements
        dataset = pd.concat(all_data, ignore_index=True)
        
        print(f"\n✓ Dataset généré: {len(dataset)} lignes, {self.n_bearings} roulements")
        print(f"  Colonnes: {list(dataset.columns)}")
        
        return dataset
    
    def visualize_bearing(self, df, bearing_id=2):
        """Visualise l'évolution des indicateurs pour un roulement"""
        data = df[df['bearing_id'] == bearing_id]
        
        fig, axes = plt.subplots(3, 2, figsize=(15, 10))
        fig.suptitle(f'Évolution du Roulement #{bearing_id}', fontsize=16, fontweight='bold')
        
        # RMS
        axes[0, 0].plot(data['timestamp'], data['RMS'], 'b-', linewidth=1.5)
        axes[0, 0].set_ylabel('RMS')
        axes[0, 0].set_title('RMS Vibratoire')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Kurtosis
        axes[0, 1].plot(data['timestamp'], data['Kurtosis'], 'r-', linewidth=1.5)
        axes[0, 1].set_ylabel('Kurtosis')
        axes[0, 1].set_title('Kurtosis')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Température
        axes[1, 0].plot(data['timestamp'], data['Temperature'], 'orange', linewidth=1.5)
        axes[1, 0].set_ylabel('Température (°C)')
        axes[1, 0].set_title('Température')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Charge
        axes[1, 1].plot(data['timestamp'], data['Load'], 'purple', linewidth=1.5)
        axes[1, 1].set_ylabel('Charge (N)')
        axes[1, 1].set_title('Charge Appliquée')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Dégradation et Health State
        ax2 = axes[2, 0]
        ax2.plot(data['timestamp'], data['Degradation'], 'g-', linewidth=2, label='Dégradation')
        ax2.set_ylabel('Dégradation', color='g')
        ax2.tick_params(axis='y', labelcolor='g')
        ax2.set_xlabel('Temps (heures)')
        ax2.grid(True, alpha=0.3)
        
        ax2_twin = ax2.twinx()
        ax2_twin.plot(data['timestamp'], data['Health_State'], 'c--', linewidth=2, label='Health State')
        ax2_twin.set_ylabel('Health State', color='c')
        ax2_twin.tick_params(axis='y', labelcolor='c')
        ax2.set_title('Dégradation et État de Santé')
        
        # RUL
        axes[2, 1].plot(data['timestamp'], data['RUL'], 'm-', linewidth=2)
        axes[2, 1].set_ylabel('RUL (heures)')
        axes[2, 1].set_xlabel('Temps (heures)')
        axes[2, 1].set_title('Remaining Useful Life (RUL)')
        axes[2, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


# ============================================================================
# UTILISATION
# ============================================================================

if __name__ == "__main__":
    
    # Initialisation du générateur
    generator = BearingDatasetGenerator(
        fs=1000,           # Fréquence échantillonnage signal (Hz)
        duration=200,      # Durée de vie simulée (heures)
        dt=0.05,           # Pas temporel (heures) -> 4000 points par roulement
        f_rotation=25,     # Fréquence rotation (Hz)
        n_bearings=10      # Nombre de roulements
    )
    
    # Génération du dataset complet
    dataset = generator.generate_dataset(
        load_types=['constant', 'fluctuating', 'increasing', 'constant', 'fluctuating',
                   'constant', 'increasing', 'fluctuating', 'constant', 'fluctuating']
    )
    
    # Affichage des premières lignes
    print("\n" + "="*80)
    print("APERÇU DU DATASET")
    print("="*80)
    print(dataset.head(10))
    
    print("\n" + "="*80)
    print("STATISTIQUES DESCRIPTIVES")
    print("="*80)
    print(dataset.describe())
    
    # Sauvegarde
    dataset.to_csv('bearing_synthetic_dataset.csv', index=False)
    print("\n✓ Dataset sauvegardé: bearing_synthetic_dataset.csv")
    
    # Visualisation d'un roulement
    print("\nGénération des visualisations...")
    for bearing_id in range(1,10):
        bearing_data =  bearing_id + 1
        generator.visualize_bearing(dataset, bearing_id=1)
        
    
    # Statistiques par roulement
    print("\n" + "="*80)
    print("DURÉE DE VIE PAR ROULEMENT")
    print("="*80)
    for bearing_id in range(1, generator.n_bearings + 1):
        bearing_data = dataset[dataset['bearing_id'] == bearing_id]
        lifetime = bearing_data['timestamp'].max()
        final_degradation = bearing_data['Degradation'].max()
        print(f"Roulement #{bearing_id}: {lifetime:.1f}h (Dégradation finale: {final_degradation:.1f})")