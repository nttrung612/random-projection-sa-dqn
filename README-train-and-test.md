# SA-DQN Training and Testing Guide

This guide provides step-by-step instructions to train and test Deep Q-Networks (DQN) and State-Adversarial Deep Q-Networks (SA-DQN) under various settings and configurations, including different attack scenarios available in this repository.

---

## 1. Training Models

We provide configuration files for several types of training in the `config/` folder. You can train a model using `train.py` and specify the configuration file.

### Basic Training Command
```bash
python train.py --config <config file>
```

### Training Configurations
The `config/` folder contains configurations for different games (e.g., Pong, RoadRunner, Freeway, BankHeist). The suffix of the config file indicates the training method:

- **`*_nat.json`**: Vanilla DQN training (Standard DQN).
  ```bash
  python train.py --config config/Pong_nat.json
  ```
- **`*_cov.json`**: SA-DQN trained with Convex Relaxation (Certified Defense).
  ```bash
  python train.py --config config/Pong_cov.json
  ```
- **`*_pgd.json`**: SA-DQN trained via PGD Adversarial Training.
  ```bash
  python train.py --config config/Pong_pgd.json
  ```
- **`*_adv.json`**: DQN with Adversarial Training (Behzadan and Munir's method).
  ```bash
  python train.py --config config/Pong_adv.json
  ```

### Advanced Training Settings
You can override default settings defined in `defaults.json` directly from the command line by appending `<key>=<value>` arguments:
- **Change Kappa (Regularization Parameter for SA-DQN):**
  ```bash
  python train.py --config config/Pong_cov.json training_config:kappa=0.01
  ```
- **Change Convex Relaxation Scheme (e.g., using IBP):**
  ```bash
  python train.py --config config/Pong_cov.json training_config:convex_start_beta=0.0
  ```

*Note: Trained models are automatically saved into directories named after the environment prefix.*

---

## 2. Testing Models

You can evaluate trained models with or without adversarial attacks using the `test.py` script. By default, the script loads the best checkpoint from the environment's training directory.

### Evaluating Without Attacks
To evaluate the natural reward of the last trained model (or the best checkpoint found):
```bash
python test.py --config config/Pong_cov.json
```

**Testing a Specific Pretrained Model:**
To evaluate a specific saved `*.pth` or `*.model` file, pass the `load_model_path` argument:
```bash
python test.py --config config/RoadRunner_cov.json test_config:load_model_path=models/RoadRunner-convex.model
```

### Evaluating Under Adversarial Attacks
We evaluate models against targeted/untargeted perturbations on state observations. The default attack is **Projected Gradient Descent (PGD)**.

- **Standard 10-Step PGD Attack:**
  ```bash
  python test.py --config config/Pong_cov.json test_config:attack=true
  ```
  *(Default number of iterations is 10, epsilon is 1/255)*
  
- **Intense 50-Step PGD Attack:**
  You can increase the number of attack iterations to stress-test the model by modifying the `test_config:attack_config:params:niters` parameter:
  ```bash
  python test.py --config config/Pong_cov.json test_config:attack=true test_config:attack_config:params:niters=50
  ```

- **Testing Specific Pre-trained Model Under Attack:**
  Combine the model path and attack flags:
  ```bash
  python test.py --config config/Pong_cov.json test_config:load_model_path=models/Pong-convex.model test_config:attack=true
  ```

### Evaluating Action Certification Rate
If you want to view the natural reward along with the **action certification rate** (provable guarantee):
```bash
python test.py --config config/Pong_cov.json test_config:certify=true
```
*(Combined with attack evaluation)*:
```bash
python test.py --config config/Pong_cov.json test_config:certify=true test_config:attack=true
```

---

## 3. Summary of Available Attacks
The evaluation pipeline (`test.py`) uses the `attacks.py` module to generate adversarial states. The primary attack used is **PGD (Projected Gradient Descent)**.

- **PGD Attack Parameters**: You can tweak the PGD parameters directly using the command line:
  - Iterations: `test_config:attack_config:params:niters=<int>`
  - Epsilon: `test_config:attack_config:params:epsilon=<float>`
  - Random Start: `test_config:attack_config:params:random_start=<true|false>`

Example of testing with a customized 20-step PGD attack, epsilon=0.01:
```bash
python test.py --config config/Pong_cov.json test_config:attack=true test_config:attack_config:params:niters=20 test_config:attack_config:params:epsilon=0.01
```
