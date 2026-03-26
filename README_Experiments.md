# SA-DQN Experiments Guide

This guide provides step-by-step instructions on how to set up your environment, install dependencies, and run various Deep Q-Network (DQN) and State-Adversarial Deep Q-Network (SA-DQN) experiments, evaluating them with and without attacks.

---

## 1. Setup Environment & Install Dependencies

Before running any experiments, you need to prepare your Python environment.

```bash
# Clone the repository and initialize submodules
git clone https://github.com/chenhongge/SA_DQN.git
cd SA_DQN
git submodule update --init

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate

# Install the required dependencies from requirements.txt
pip install -r requirements.txt
```

If you plan to use pre-trained models, you can download and extract them:
```bash
wget http://download.huan-zhang.com/models/robust-drl/dqn/sa-dqn-models.tar.gz
tar xvf sa-dqn-models.tar.gz
```

---

## 2. Model Training Experiments

We provide configuration files for several types of training in the `config/` folder:
- **`*_nat.json`**: Vanilla DQN training.
- **`*_cov.json`**: SA-DQN trained with Convex Relaxation.
- **`*_pgd.json`**: SA-DQN trained via PGD Adversarial Training.
- **`*_adv.json`**: DQN with Adversarial Training (Behzadan and Munir).

### Train a Vanilla DQN 
To train a standard DQN (for instance, on the Pong environment):
```bash
python train.py --config config/Pong_nat.json
```

### Train SA-DQN with Convex Relaxation
To train a robust SA-DQN model using the certified defense convex relaxation:
```bash
python train.py --config config/Pong_cov.json
```

*(You can replace `Pong` with `RoadRunner`, `Freeway`, or `BankHeist` by using their corresponding configuration files).*

---

## 3. Performance Evaluation Experiments (Without Attacks)

To evaluate a model without adversarial perturbations in the environment, use the `test.py` script. The script automatically seeks out the best checkpoint in your environment folder if a specific model path isn't provided. 

### Evaluate Last Trained Model
```bash
python test.py --config config/Pong_cov.json
```

### Evaluate a Specific Pre-trained Model
You can evaluate a specific saved model by supplying `test_config:load_model_path`:
```bash
python test.py --config config/RoadRunner_cov.json test_config:load_model_path=models/RoadRunner-convex.model
```

---

## 4. Performance Evaluation Experiments (With Attacks)

You can attack the environment's state observations with untargeted Projected Gradient Descent (PGD) attacks directly from the command line by passing the `test_config:attack=true` argument. 

### Standard 10-Step PGD Attack
```bash
# Evaluate the Vanilla Pong model under a generic 10-step PGD attack
python test.py --config config/Pong_nat.json test_config:attack=true test_config:load_model_path=models/Pong-natural.model

# Evaluate the Convex SA-DQN Pong model under a generic 10-step PGD attack
python test.py --config config/Pong_cov.json test_config:attack=true test_config:load_model_path=models/Pong-convex.model
```

### Intense 50-Step PGD Attack
To stress test the model further, you can increase the number of iterations in the attack parameters to `50` (or any other number):
```bash
python test.py --config config/Pong_cov.json test_config:attack=true test_config:attack_config:params:niters=50 test_config:load_model_path=models/Pong-convex.model
```

### Evaluating Action Certification Rate
If you want to view the natural reward **together** with the model's action certification rate:
```bash
python test.py --config config/Pong_cov.json test_config:certify=true test_config:load_model_path=models/Pong-convex.model
```

---

## 5. Known Issues & Troubleshooting

The original repository was designed for an older version of the `gym` library (<0.26.0) and had some background resource leaks. If you clone the original code, you may encounter the following issues. We have patched the codebase in this version to solve them natively.

### 1. `ValueError: too many values to unpack (expected 4)`
Older `gym` versions returned a 4-tuple on `env.step()`. Newer versions (>=0.26.0) return a 5-tuple: `(obs, reward, terminated, truncated, info)`, and a 2-tuple on `env.reset()`: `(obs, info)`. 
- **The Fix**: We updated all environment wrappers in `common/wrappers.py`, as well as the execution loops inside `test.py`, `train.py`, and `async_env.py` to natively capture the 5-tuple `.step()` variables and 2-tuple `.reset()` variables instead of downgrading Gym or raising the compilation error. 

### 2. `ResourceWarning` Unclosed Files & Multiprocessing Pools
Running `test.py` or `train.py` normally left background logging files tracking output metrics unclosed and `multiprocessing` worker pools active after completion. 
- **The Fix**: We applied `.close()` cleanup routines to the custom `Logger` class in `utils.py`, the `AsyncEnv` in `async_env.py`, and the `AsyncReplayBuffer` in `async_rb.py`. Then we appended shutdown behaviors at the bottom of the execution scripts so they securely close all background resources before exiting.
