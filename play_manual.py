import time
from balatro_env import BalatroEnv


def print_game_state(env):
    """
    Display the current game state in the terminal.
    
    Args:
        env: The BalatroEnv instance to display.
    """
    print("\n" + "="*50)
    print(f"Money: ${env.money} | Hands: {env.hands_left} | Discards: {env.discards_left}")
    print(f"Target: {env.target_score} | Score: {env.current_score}")
    print(f"Ante: {env.ante}")
    print("-" * 50)
    
    # Show Hand
    print("YOUR HAND:")
    hand = env.deck_manager.hand
    for i, card in enumerate(hand):
        # Mark selected cards with an asterisk [*]
        prefix = "[*]" if i in env.selected_indices else "[ ]"
        print(f"{i}: {prefix} {card}")
    print("="*50)

def main():
    """
    Run the manual test mode for playing Balatro interactively.
    
    Allows the user to select cards, play hands, and discard cards
    using keyboard input. Useful for testing the environment.
    """
    env = BalatroEnv(deck_type="Red Deck")
    obs, _ = env.reset()
    
    terminated = False
    
    print("BALATRO RL - MANUAL TEST MODE")
    
    while not terminated:
        print_game_state(env)
        
        # Display Controls
        print("\nControls:")
        print(" - Number (0-N): Select/Deselect Card")
        print(" - p: Play Hand")
        print(" - d: Discard Hand")
        print(" - q: Quit")
        
        user_input = input("Action > ").strip().lower()
        
        if user_input == 'q':
            print("Exiting...")
            break
            
        elif user_input == 'p':
            # Action 20: Play Hand
            print(">> Playing Hand...")
            obs, reward, terminated, _, info = env.step(20)
            
            if reward == -0.1:
                print("Error: No cards selected or no hands left.")
            elif reward == -10:
                print("Game Over: You lost the run.")
            else:
                print(f"Hand played. Score added. (Reward: {reward})")
                
        elif user_input == 'd':
            # Action 21: Discard Hand
            print("Discarding cards...")
            obs, reward, terminated, _, info = env.step(21)
            
            if reward == -0.1:
                print("Error: No cards selected or no discards left.")
                
        elif user_input.isdigit():
            # Card Selection (Action 0-19)
            idx = int(user_input)
            if 0 <= idx < len(env.deck_manager.hand):
                env.step(idx)  # Toggle selection
            else:
                print("Invalid card index.")
        else:
            print("Invalid command.")
            
        # Small delay for better UX
        time.sleep(0.5)

if __name__ == "__main__":
    main()