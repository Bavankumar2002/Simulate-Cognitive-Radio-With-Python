import matplotlib
matplotlib.use('Agg')  # FIX: Must be before importing pyplot

from flask import Flask, render_template, request
import numpy as np
import random
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)

class CognitiveRadioEnv:
    def __init__(self, pu_probabilities):
        self.pu_probabilities = pu_probabilities
        self.num_channels = len(pu_probabilities)

    def get_spectrum_state(self):
        return [1 if random.random() < p else 0 for p in self.pu_probabilities]

    def step(self, action):
        current_spectrum = self.get_spectrum_state()
        # Ensure action is within bounds
        action = min(action, self.num_channels - 1)
        if current_spectrum[action] == 1:
            return -10
        else:
            return 10

def run_simulation(episodes, lr, epsilon, pu_probs):
    num_channels = len(pu_probs)
    env = CognitiveRadioEnv(pu_probs)
    q_table = np.zeros(num_channels)
    history = []

    for _ in range(episodes):
        if random.random() < epsilon:
            action = random.randint(0, num_channels - 1)
        else:
            action = np.argmax(q_table)
        
        reward = env.step(action)
        q_table[action] += lr * (reward - q_table[action])
        history.append(reward)

    # Generate Plot
    plt.figure(figsize=(8, 4))
    
    # FIX: Check if we have enough data for a moving average
    window_size = min(len(history), 20)
    if window_size > 0:
        moving_avg = np.convolve(history, np.ones(window_size)/window_size, mode='valid')
        plt.plot(moving_avg, color='blue', label='Avg Reward')
    else:
        plt.plot(history, color='blue', label='Reward')
        
    plt.title(f"Learning Progress (Episodes: {episodes})")
    plt.xlabel("Episodes")
    plt.ylabel("Reward")
    plt.grid(True)
    
    # Convert plot to base64 string
    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode('utf8')
    plt.close('all') # FIX: Properly close plot to free memory

    return plot_url, q_table.tolist(), np.argmax(q_table)

@app.route('/', methods=['GET', 'POST'])
def index():
    results = None
    error = None
    if request.method == 'POST':
        try:
            # Get User Inputs
            episodes = int(request.form.get('episodes', 500))
            lr = float(request.form.get('lr', 0.1))
            epsilon = float(request.form.get('epsilon', 0.2))
            pu_probs_str = request.form.get('pu_probs', "0.8, 0.2, 0.5, 0.1, 0.9")
            
            # Clean and validate probabilities
            pu_probs = [float(x.strip()) for x in pu_probs_str.split(',') if x.strip()]
            
            if episodes < 1:
                error = "Episodes must be at least 1."
            elif not pu_probs:
                error = "Please provide at least one channel probability."
            else:
                plot_url, q_values, best_channel = run_simulation(episodes, lr, epsilon, pu_probs)
                results = {
                    "plot_url": plot_url,
                    "q_values": [round(v, 2) for v in q_values],
                    "best_channel": best_channel
                }
        except Exception as e:
            error = f"Input Error: {str(e)}"

    return render_template('index.html', results=results, error=error)

if __name__ == '__main__':
    app.run(debug=True)