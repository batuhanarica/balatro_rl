# Balatro RL

A reinforcement learning environment and training framework for the roguelike deck-building card game Balatro, built with Gymnasium and Stable-Baselines3.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Technologies](#technologies)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Environment Details](#environment-details)
- [Training](#training)
- [Testing](#testing)
- [License](#license)
- [Contact](#contact)

## Overview

This project implements a complete reinforcement learning pipeline for playing Balatro, a poker-based roguelike game. The environment simulates all core game mechanics including hand scoring, joker effects, consumables, shop management, and ante progression. A MaskablePPO agent learns to play the game through action masking, ensuring only valid actions are selected at each step.

## Features

- **Complete Game Simulation**: Full implementation of Balatro mechanics including 15+ deck types, poker hand scoring, and ante progression
- **Action Masking**: Invalid actions are masked during training, improving learning efficiency
- **16 Deck Types**: Red, Blue, Yellow, Green, Black, Magic, Nebula, Ghost, Abandoned, Checkered, Zodiac, Painted, Anaglyph, Plasma, and Erratic decks
- **Joker System**: 20+ joker types with passive, scaling, suit-based, and modifier effects
- **Consumable System**: Tarot, Planet, and Spectral cards with enhancement, edition, and seal modifications
- **Shop Mechanics**: Dynamic shop with buying, selling, and reroll functionality
- **Dense Reward Shaping**: Rewards for hand quality, score progress, and strategic decisions
- **Parallel Training**: Multi-environment training with SubprocVecEnv for faster data collection
- **Comprehensive Test Suite**: Unit tests for all components with Gym compliance verification
- **Training Dashboard**: Real-time visualization of reward, episode length, and ante progression

## Technologies

| Category | Technology |
|----------|------------|
| Language | Python 3.10+ |
| RL Framework | Stable-Baselines3, sb3-contrib |
| Environment | Gymnasium |
| Deep Learning | PyTorch |
| Numerical | NumPy |
| Data Analysis | Pandas |
| Visualization | Matplotlib |

## Installation

### Prerequisites

- Python 3.10 or higher
- CUDA-compatible GPU (optional, for accelerated training)

### Steps

1. Clone the repository:
```bash
git clone https://github.com/batuhanarica/balatro-rl.git
cd balatro-rl
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or
venv\Scripts\activate     # Windows
```

3. Install dependencies:
```bash
pip install gymnasium numpy torch stable-baselines3 sb3-contrib pandas matplotlib
```

## Usage

### Training an Agent

Run the training script to train a MaskablePPO agent:

```bash
python train.py
```

Training parameters can be modified in `train.py`:
- `TOTAL_TIMESTEPS`: Total training steps (default: 10,000,000)
- `N_ENVS`: Number of parallel environments (default: 8)
- `BATCH_SIZE`: Minibatch size (default: 256)
- `LEARNING_RATE`: Learning rate (default: 0.0001)

### Evaluating a Trained Model

```bash
python train.py eval models/balatro_champion_v1.zip
```

### Viewing Training Progress

```bash
python train.py plot
```

### Manual Play Mode

Test the environment interactively:

```bash
python play_manual.py
```

Controls:
- `0-N`: Select/deselect card by index
- `p`: Play selected hand
- `d`: Discard selected cards
- `q`: Quit

### Heuristic Agent Simulation

Run a rule-based agent for comparison:

```bash
python simulate_run.py
```

### Running Tests

```bash
python test.py           # Standard tests
python test.py --all     # All tests including stress tests
python test.py --gym     # Gym compliance tests only
python test.py --mask    # Action mask tests only
```

## Project Structure

```
balatro/
├── balatro_env.py        # Main Gymnasium environment
├── deck_manager.py       # Card and deck management
├── jokers.py             # Joker definitions and effects
├── scoring_engine.py     # Poker hand identification and scoring
├── shop_manager.py       # Shop mechanics and item definitions
├── consumable_handler.py # Consumable card effect execution
├── train.py              # MaskablePPO training script
├── test.py               # Comprehensive test suite
├── play_manual.py        # Interactive manual testing
├── simulate_run.py       # Heuristic agent simulation
├── info.txt              # Project notes
├── logs/                 # Training logs and graphs
│   ├── training_log.csv
│   └── training_dashboard.png
├── models/
|   ├── balatro_ppo_500000_steps.zip
|   ├── ...
|   ├── balatro_ppo_final.zip
└── saved_models/               # Saved model checkpoints
    └── balatro_champion_v1.zip
```

### Module Reference

#### balatro_env.py

Main environment class implementing the Gymnasium interface.

| Class | Description |
|-------|-------------|
| `BalatroEnv` | Gymnasium environment bridging RL agent with game logic |

Key Methods:
- `reset()`: Initialize a new game
- `step(action)`: Execute an action and return observation, reward, done, info
- `action_masks()`: Return binary mask of valid actions

Action Space (96 discrete actions):
- 0-19: Select/deselect card
- 20: Play hand
- 21: Discard selected cards
- 22-41: Use consumable
- 42-61: Sell joker
- 62-81: Sell consumable
- 82-91: Buy from shop
- 92: Reroll shop
- 93: Close/skip shop
- 94: Open shop
- 95: Go to next round

#### deck_manager.py

Card representation and deck operations.

| Class | Description |
|-------|-------------|
| `Card` | Single card with rank, suit, enhancement, edition, and seal |
| `DeckManager` | Deck lifecycle: building, shuffling, dealing, discarding |

Card Modifications:
- Enhancements: Bonus, Mult, Wild, Glass, Steel, Stone, Gold, Lucky
- Editions: Foil, Holo, Poly, Negative
- Seals: Red, Blue, Gold, Purple

#### jokers.py

Joker definitions and effect calculations.

| Class | Description |
|-------|-------------|
| `Joker` | Joker instance with name, edition, and scaling counter |
| `EffectType` | Enum for effect categories (Passive, Scaling, Suit-based, etc.) |
| `EffectTarget` | Enum for effect targets (Global, Played Cards, Held Cards, etc.) |

Key Methods:
- `trigger(context, index)`: Calculate joker contribution to score
- `to_vector()`: Convert to neural network input format
- `get_rule_modifiers()`: Return game rule modifications

#### scoring_engine.py

Poker hand identification and score calculation.

| Class | Description |
|-------|-------------|
| `ScoringEngine` | Hand identification and score calculation |
| `HandType` | Enum for poker hands (High Card through Flush Five) |

Key Methods:
- `identify_hand(cards, modifiers)`: Determine best poker hand
- `calculate_score(cards, jokers)`: Compute final score with all bonuses
- `apply_planet_card(hand_type)`: Level up a hand type

Supported Hands:
- Standard: High Card, Pair, Two Pair, Three of a Kind, Straight, Flush, Full House, Four of a Kind, Straight Flush, Royal Flush
- Balatro Special: Five of a Kind, Flush House, Flush Five

#### shop_manager.py

Shop mechanics and consumable definitions.

| Class | Description |
|-------|-------------|
| `ShopManager` | Shop state, buying, selling, and rerolling |
| `Consumable` | Consumable item instance |
| `ItemType` | Enum for item types (Joker, Tarot, Planet, Spectral, Voucher, Pack) |

Key Methods:
- `generate_shop()`: Create new shop inventory
- `buy_item(slot, money, jokers, consumables, limits)`: Purchase an item
- `reroll(money, reroll_cost)`: Refresh shop contents

#### consumable_handler.py

Execution of consumable card effects.

| Class | Description |
|-------|-------------|
| `ConsumableHandler` | Main handler mapping actions to game logic |
| `UseResult` | Result container for consumable usage |
| `ConsumableContext` | Context object holding game references |
| `Enhancement` | Enum for card enhancements |
| `Edition` | Enum for card editions |
| `Seal` | Enum for card seals |

Key Methods:
- `use_consumable(consumable, context)`: Execute a consumable effect

#### train.py

Training script with MaskablePPO.

| Class | Description |
|-------|-------------|
| `DetailedLoggerCallback` | Custom callback logging episode data to CSV |
| `TrainingCallback` | Progress logging callback |

Key Functions:
- `train()`: Main training loop with parallel environments
- `evaluate(model_path, n_episodes)`: Evaluate a trained model
- `plot_results()`: Generate training dashboard

#### test.py

Comprehensive test suite.

| Function | Description |
|----------|-------------|
| `test_cards()` | Card creation, modification, and tensor conversion |
| `test_jokers()` | Joker effects and scaling mechanics |
| `test_shop()` | Shop generation, buying, and selling |
| `test_scoring()` | Hand identification and score calculation |
| `test_consumables()` | Consumable effect execution |
| `test_environment()` | Environment reset, step, and observation |
| `run_gym_compliance_test()` | Gymnasium interface compliance |
| `test_action_mask()` | Action mask validity |
| `test_dense_rewards()` | Reward signal verification |

#### simulate_run.py

Heuristic agent for baseline comparison.

| Class | Description |
|-------|-------------|
| `HeuristicAgent` | Rule-based agent using poker strategy heuristics |

Key Methods:
- `get_action(obs)`: Select action based on game state
- `_find_best_combination(hand)`: Identify optimal card selection

## Environment Details

### Observation Space

The observation is a flattened vector containing:
- Hand cards (20 x 9 features each)
- Jokers (20 x 16 features each)
- Consumables (20 x 8 features each)
- Game state (money, hands, discards, score, target, ante, blind, phase)
- Selected card indices

### Reward Structure

| Event | Reward |
|-------|--------|
| Beat blind | +1.0 to +3.0 (scales with blind type) |
| Beat ante | +5.0 |
| Win run (ante 8+) | +50.0 |
| Lose run | -10.0 |
| Hand type bonus | +0.0 to +1.0 (based on hand quality) |
| Score progress | Proportional to target completion |
| Invalid action | -0.1 |
| Timeout | -5.0 |

### Deck Configurations

Each deck type has unique starting stats and special rules:

| Deck | Special Feature |
|------|-----------------|
| Red Deck | Balanced starting stats |
| Blue Deck | +1 Hand, -1 Discard |
| Yellow Deck | +$10 starting money |
| Green Deck | No interest, money per hand/discard |
| Black Deck | +1 Joker slot, -1 Hand |
| Abandoned Deck | No face cards in deck |
| Painted Deck | +2 Hand size, -1 Joker slot |
| Plasma Deck | Balanced chips/mult scoring |

## Training

### Recommended Hardware

- GPU: NVIDIA RTX 3060 or better
- RAM: 16GB+
- Storage: 1GB for logs and checkpoints

### Training Progress

The agent typically shows improvement milestones at:
- 500K steps: Learns basic hand playing
- 2M steps: Consistent ante 3-4 completion
- 5M steps: Reaches ante 6-7 regularly
- 10M steps: 70%+ win rate possible

### Checkpoints

Models are automatically saved every 1M steps to `models/` directory.

## Testing

Run the full test suite to verify all components:

```bash
python test.py --all
```

Test categories:
- **Card Tests**: Deck building, card modifications, tensor conversion
- **Joker Tests**: Effect triggers, scaling, copy effects
- **Shop Tests**: Generation, purchasing, selling
- **Scoring Tests**: Hand identification, score calculation
- **Consumable Tests**: Effect execution, result handling
- **Environment Tests**: Reset, step, observation, action masks
- **Gym Compliance**: Gymnasium interface standards
- **Stress Tests**: Long episode stability

## License

This project is licensed under the MIT License.

```
MIT License

Copyright (c) 2025

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Contact

- GitHub: [batuhanarica](https://github.com/batuhanarica)

---

**Disclaimer**: This project is a fan-made educational implementation for reinforcement learning research. Balatro is a registered trademark of LocalThunk.
