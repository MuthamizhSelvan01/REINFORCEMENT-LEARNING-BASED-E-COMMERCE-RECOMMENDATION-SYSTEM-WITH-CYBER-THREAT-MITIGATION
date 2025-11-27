import numpy as np
import sqlite3
import pickle
import random
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from collections import defaultdict, deque
import tensorflow as tf
from tensorflow import keras

# Configure TensorFlow for CPU optimization
tf.config.threading.set_intra_op_parallelism_threads(0)
tf.config.threading.set_inter_op_parallelism_threads(0)
tf.config.set_visible_devices([], 'GPU')

class EnhancedRecommendationAgent:
    def __init__(self, n_products=74, n_categories=8, state_size=20, action_size=4, learning_rate=0.001):
        self.n_products = n_products
        self.n_categories = n_categories
        self.state_size = state_size
        self.action_size = action_size  # view, click, like, buy
        self.learning_rate = learning_rate
        
        # Deep Q-Network parameters
        self.memory = deque(maxlen=10000)
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.batch_size = 32
        
        # Product and category mappings
        self.product_embeddings = {}
        self.category_mappings = {}
        self.user_profiles = {}
        
        # Build neural network
        self.model = self._build_model()
        self.target_model = self._build_model()
        self.update_target_model()
        
        # Initialize mappings
        self._initialize_product_mappings()
        
        # Training metrics
        self.training_history = {
            'rewards': [],
            'epsilon': [],
            'loss': [],
            'accuracy': []
        }
        
    def _initialize_product_mappings(self):
        """Initialize product and category mappings from database"""
        conn = sqlite3.connect('ecommerce.db')
        cursor = conn.cursor()
        
        # Get all categories
        cursor.execute('SELECT DISTINCT category FROM products')
        categories = [row[0] for row in cursor.fetchall()]
        self.category_mappings = {cat: i for i, cat in enumerate(categories)}
        
        # Get all products with their features
        cursor.execute('SELECT id, name, price, category FROM products')
        for product_id, name, price, category in cursor.fetchall():
            # Create simple product embedding based on price tier and category
            price_tier = min(int(price / 100), 9)  # 0-9 price tiers
            cat_id = self.category_mappings.get(category, 0)
            
            self.product_embeddings[product_id] = {
                'price_tier': price_tier,
                'category_id': cat_id,
                'name_hash': hash(name.lower()) % 100
            }
        
        conn.close()
        
    def _build_model(self):
        """Build enhanced neural network with product context"""
        model = keras.Sequential([
            keras.layers.Dense(128, input_dim=self.state_size, activation='relu'),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dense(self.action_size, activation='linear')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae']
        )
        return model
    
    def update_target_model(self):
        """Copy weights from main model to target model"""
        self.target_model.set_weights(self.model.get_weights())
    
    def get_state_vector(self, user_id):
        """Create comprehensive state vector from user interactions"""
        conn = sqlite3.connect('ecommerce.db')
        cursor = conn.cursor()
        
        # Get user's recent interactions (last 15)
        cursor.execute('''
            SELECT ui.product_id, ui.action, ui.reward, ui.timestamp, p.category, p.price
            FROM user_interactions ui
            JOIN products p ON ui.product_id = p.id
            WHERE ui.user_id = ? 
            ORDER BY ui.timestamp DESC 
            LIMIT 15
        ''', (user_id,))
        interactions = cursor.fetchall()
        
        # Initialize state vector
        state = np.zeros(self.state_size)
        
        if not interactions:
            conn.close()
            return state.reshape(1, -1)
        
        # Recent interaction patterns (elements 0-4)
        action_weights = {'view': 0.2, 'click': 0.5, 'like': 0.8, 'cart': 0.9, 'buy': 1.0, 'search': 0.3}
        for i, (product_id, action, reward, timestamp, category, price) in enumerate(interactions[:5]):
            state[i] = action_weights.get(action, 0)
        
        # Category preferences (elements 5-12)
        category_scores = defaultdict(float)
        for product_id, action, reward, timestamp, category, price in interactions:
            weight = action_weights.get(action, 0)
            # Add recency bonus
            days_ago = (datetime.now() - datetime.fromisoformat(timestamp)).days
            recency_bonus = max(0, 1 - days_ago / 30)  # Decay over 30 days
            category_scores[category] += (weight + recency_bonus)
        
        # Normalize and fill category preferences
        max_score = max(category_scores.values()) if category_scores else 1
        categories = list(self.category_mappings.keys())[:8]
        for i, category in enumerate(categories):
            state[5 + i] = category_scores[category] / max_score
        
        # Price preferences (elements 13-15)
        price_preferences = [0, 0, 0]  # low, medium, high
        for product_id, action, reward, timestamp, category, price in interactions:
            weight = action_weights.get(action, 0)
            if price < 50:
                price_preferences[0] += weight
            elif price < 200:
                price_preferences[1] += weight
            else:
                price_preferences[2] += weight
        
        total_price_interactions = sum(price_preferences)
        if total_price_interactions > 0:
            for i in range(3):
                state[13 + i] = price_preferences[i] / total_price_interactions
        
        # User engagement metrics (elements 16-19)
        state[16] = min(len(interactions) / 50.0, 1.0)  # Total interactions (normalized)
        
        # Average reward
        rewards = [float(reward) for _, _, reward, _, _, _ in interactions if reward]
        state[17] = np.mean(rewards) / 2.0 if rewards else 0  # Normalize assuming max reward ~2
        
        # Recency of last interaction
        if interactions:
            last_timestamp = interactions[0][3]
            hours_since = (datetime.now() - datetime.fromisoformat(last_timestamp)).total_seconds() / 3600
            state[18] = max(0, 1 - hours_since / 24)  # 1 for recent, 0 for >24h old
        
        # Session activity (purchases in last 7 days)
        cursor.execute('''
            SELECT COUNT(*) FROM purchased_products 
            WHERE user_id = ? AND purchase_date > datetime('now', '-7 days')
        ''', (user_id,))
        recent_purchases = cursor.fetchone()[0]
        state[19] = min(recent_purchases / 10.0, 1.0)
        
        conn.close()
        return state.reshape(1, -1)
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in replay memory"""
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state, available_products=None):
        """Choose action using epsilon-greedy policy"""
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        
        q_values = self.model.predict(state, verbose=0)
        return np.argmax(q_values[0])
    
    def replay(self, batch_size=32):
        """Train the model on a batch of experiences"""
        if len(self.memory) < batch_size:
            return None
        
        minibatch = random.sample(self.memory, batch_size)
        states = np.vstack([e[0] for e in minibatch])
        actions = np.array([e[1] for e in minibatch])
        rewards = np.array([e[2] for e in minibatch])
        next_states = np.vstack([e[3] for e in minibatch])
        dones = np.array([e[4] for e in minibatch])
        
        # Predict Q-values
        current_q_values = self.model.predict(states, verbose=0)
        next_q_values = self.target_model.predict(next_states, verbose=0)
        
        # Calculate target Q-values
        target_q_values = current_q_values.copy()
        for i in range(batch_size):
            if dones[i]:
                target_q_values[i][actions[i]] = rewards[i]
            else:
                target_q_values[i][actions[i]] = rewards[i] + 0.95 * np.max(next_q_values[i])
        
        # Train the model
        history = self.model.fit(states, target_q_values, epochs=1, verbose=0, batch_size=batch_size)
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        
        loss = history.history['loss'][0]
        self.training_history['loss'].append(loss)
        self.training_history['epsilon'].append(self.epsilon)
        
        return loss
    
    def get_product_score(self, user_state, product):
        """Calculate personalized score for a product"""
        # Get base Q-values
        q_values = self.model.predict(user_state, verbose=0)[0]
        base_score = np.mean(q_values)  # Average across all actions
        
        # Add product-specific bonuses
        product_id = product['id']
        if product_id in self.product_embeddings:
            embedding = self.product_embeddings[product_id]
            
            # Category affinity bonus (from state vector elements 5-12)
            cat_preference = user_state[0][5 + embedding['category_id']] if embedding['category_id'] < 8 else 0
            base_score += cat_preference * 0.3
            
            # Price tier preference
            price = product['price']
            if price < 50 and user_state[0][13] > 0.5:  # Prefers low price
                base_score += 0.2
            elif 50 <= price < 200 and user_state[0][14] > 0.5:  # Prefers medium price
                base_score += 0.2
            elif price >= 200 and user_state[0][15] > 0.5:  # Prefers high price
                base_score += 0.2
        
        return base_score
    
    def get_recommendations(self, user_id, products, n_recommendations=8):
        """Get personalized product recommendations"""
        if not products:
            return []
        
        # Get user state
        user_state = self.get_state_vector(user_id)
        
        # Get purchased products to exclude
        conn = sqlite3.connect('ecommerce.db')
        cursor = conn.cursor()
        cursor.execute('SELECT product_id FROM purchased_products WHERE user_id = ?', (user_id,))
        purchased_products = {row[0] for row in cursor.fetchall()}
        conn.close()
        
        # Score all available products
        product_scores = []
        for product in products:
            # Skip purchased products
            if product['id'] in purchased_products:
                continue
                
            score = self.get_product_score(user_state, product)
            # Add some randomness for exploration
            score += random.uniform(-0.1, 0.1)
            
            product_scores.append((product, score))
        
        # Sort by score and return top recommendations
        product_scores.sort(key=lambda x: x[1], reverse=True)
        recommended_products = [p[0] for p in product_scores[:n_recommendations]]
        
        # Log recommendation for analysis
        recommended_ids = [p['id'] for p in recommended_products]
        print(f"[RECOMMENDATION] User {user_id}: {recommended_ids}")
        
        return recommended_products
    
    def save_model(self, filepath):
        """Save the trained model and mappings"""
        # Save models
        self.model.save(f"{filepath}_main.h5")
        self.target_model.save(f"{filepath}_target.h5")
        
        # Save mappings and history
        model_data = {
            'product_embeddings': self.product_embeddings,
            'category_mappings': self.category_mappings,
            'training_history': self.training_history,
            'epsilon': self.epsilon
        }
        
        with open(f"{filepath}_data.pkl", 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, filepath):
        """Load a previously trained model"""
        try:
            self.model = keras.models.load_model(f"{filepath}_main.h5")
            self.target_model = keras.models.load_model(f"{filepath}_target.h5")
            
            with open(f"{filepath}_data.pkl", 'rb') as f:
                model_data = pickle.load(f)
                self.product_embeddings = model_data.get('product_embeddings', {})
                self.category_mappings = model_data.get('category_mappings', {})
                self.training_history = model_data.get('training_history', {'rewards': [], 'epsilon': [], 'loss': []})
                self.epsilon = model_data.get('epsilon', 0.1)
                
            print("Enhanced model loaded successfully!")
            
            # Re-initialize mappings in case products changed
            self._initialize_product_mappings()
            
        except Exception as e:
            print(f"Could not load model: {e}")
            self.model = self._build_model()
            self.target_model = self._build_model()
            self._initialize_product_mappings()


class ModelTrainer:
    def __init__(self, agent):
        self.agent = agent
        self.training_stats = {
            'total_episodes': 0,
            'total_rewards': 0,
            'average_reward': 0
        }
    
    def train_on_historical_data(self, epochs=10, update_target_freq=100):
        """Train the model on actual historical interaction data"""
        conn = sqlite3.connect('ecommerce.db')
        cursor = conn.cursor()
        
        # Get all users with sufficient interactions
        cursor.execute('''
            SELECT user_id, COUNT(*) as interaction_count 
            FROM user_interactions 
            GROUP BY user_id 
            HAVING interaction_count >= 3
            ORDER BY interaction_count DESC
        ''')
        users_data = cursor.fetchall()
        
        if not users_data:
            print("No users with sufficient interaction data found!")
            conn.close()
            return
        
        print(f"Training on data from {len(users_data)} users with real interactions...")
        
        total_episodes = 0
        
        for epoch in range(epochs):
            epoch_rewards = []
            epoch_losses = []
            
            # Shuffle users each epoch
            random.shuffle(users_data)
            
            for user_id, interaction_count in users_data:
                # Get user's interaction sequence
                cursor.execute('''
                    SELECT product_id, action, reward, timestamp 
                    FROM user_interactions
                    WHERE user_id = ?
                    ORDER BY timestamp ASC
                ''', (user_id,))
                interactions = cursor.fetchall()
                
                if len(interactions) < 2:
                    continue
                
                # Create training episodes from sequential interactions
                user_rewards = []
                
                for i in range(len(interactions) - 1):
                    # Get state before action
                    current_interactions = interactions[:i+1]
                    
                    # Simulate state by temporarily creating interaction history
                    current_state = self.agent.get_state_vector(user_id)
                    
                    # Map action to index
                    action_map = {'view': 0, 'click': 1, 'like': 2, 'cart': 3, 'buy': 3, 'search': 1}
                    action_idx = action_map.get(interactions[i][1], 0)
                    
                    # Get reward (use actual reward if available, otherwise calculate)
                    reward = float(interactions[i][2]) if interactions[i][2] else self._calculate_reward(interactions[i][1])
                    
                    # Add temporal bonus for recent interactions
                    interaction_time = datetime.fromisoformat(interactions[i][3])
                    days_old = (datetime.now() - interaction_time).days
                    temporal_bonus = max(0, 1 - days_old / 60) * 0.1  # Decay over 60 days
                    reward += temporal_bonus
                    
                    # Get next state
                    next_state = self.agent.get_state_vector(user_id)
                    
                    # Check if this is the last interaction
                    done = (i == len(interactions) - 2)
                    
                    # Store experience
                    self.agent.remember(current_state, action_idx, reward, next_state, done)
                    
                    user_rewards.append(reward)
                    total_episodes += 1
                
                epoch_rewards.extend(user_rewards)
                
                # Train on batches
                if len(self.agent.memory) >= self.agent.batch_size:
                    loss = self.agent.replay(self.agent.batch_size)
                    if loss is not None:
                        epoch_losses.append(loss)
                
                # Update target model periodically
                if total_episodes % update_target_freq == 0:
                    self.agent.update_target_model()
                    print(f"Updated target model at episode {total_episodes}")
            
            # Calculate epoch statistics
            avg_reward = np.mean(epoch_rewards) if epoch_rewards else 0
            avg_loss = np.mean(epoch_losses) if epoch_losses else 0
            
            print(f"Epoch {epoch+1}/{epochs} - Users: {len(users_data)}, "
                  f"Avg Reward: {avg_reward:.3f}, Avg Loss: {avg_loss:.3f}, "
                  f"Epsilon: {self.agent.epsilon:.3f}, Episodes: {total_episodes}")
            
            # Store training history
            self.agent.training_history['rewards'].append(avg_reward)
        
        conn.close()
        
        # Update training stats
        self.training_stats['total_episodes'] = total_episodes
        self.training_stats['average_reward'] = np.mean(epoch_rewards) if epoch_rewards else 0
        
        print(f"\nTraining completed! Total episodes: {total_episodes}")
    
    def _calculate_reward(self, action):
        """Calculate reward based on action type"""
        return {
            'view': 0.1,
            'click': 0.5, 
            'like': 1.0,
            'cart': 1.5,
            'buy': 2.0,
            'search': 0.3
        }.get(action, 0.1)
    
    def evaluate_model(self):
        """Evaluate the trained model with real users"""
        conn = sqlite3.connect('ecommerce.db')
        cursor = conn.cursor()
        
        # Get all products
        cursor.execute('SELECT id, name, price, category, description FROM products')
        products = []
        for row in cursor.fetchall():
            products.append({
                'id': row[0], 'name': row[1], 'price': row[2],
                'category': row[3], 'description': row[4]
            })
        
        # Get users with interactions for testing
        cursor.execute('''
            SELECT DISTINCT user_id FROM user_interactions 
            ORDER BY user_id LIMIT 5
        ''')
        test_users = [row[0] for row in cursor.fetchall()]
        
        print(f"\nEvaluating model with {len(test_users)} real users...")
        
        for user_id in test_users:
            # Get user's interaction history for context
            cursor.execute('''
                SELECT p.name, ui.action FROM user_interactions ui
                JOIN products p ON ui.product_id = p.id
                WHERE ui.user_id = ?
                ORDER BY ui.timestamp DESC LIMIT 5
            ''', (user_id,))
            recent_interactions = cursor.fetchall()
            
            print(f"\nUser {user_id} - Recent interactions:")
            for product_name, action in recent_interactions[:3]:
                print(f"  {action}: {product_name}")
            
            # Get recommendations
            recommendations = self.agent.get_recommendations(user_id, products, 4)
            print(f"Recommendations:")
            for i, product in enumerate(recommendations, 1):
                print(f"  {i}. {product['name']} ({product['category']}) - ${product['price']:.2f}")
        
        conn.close()
    
    def analyze_user_preferences(self):
        """Analyze learned user preferences"""
        conn = sqlite3.connect('ecommerce.db')
        cursor = conn.cursor()
        
        cursor.execute('SELECT DISTINCT user_id FROM user_interactions LIMIT 10')
        users = [row[0] for row in cursor.fetchall()]
        
        print("\nUser Preference Analysis:")
        for user_id in users:
            state = self.agent.get_state_vector(user_id)
            
            # Analyze category preferences (elements 5-12)
            categories = list(self.agent.category_mappings.keys())
            cat_prefs = state[0][5:13]
            
            # Find top preferred categories
            top_categories = sorted(zip(categories, cat_prefs), key=lambda x: x[1], reverse=True)[:3]
            
            # Analyze price preferences (elements 13-15)
            price_prefs = state[0][13:16]
            price_labels = ['Low (<$50)', 'Medium ($50-200)', 'High (>$200)']
            top_price = max(zip(price_labels, price_prefs), key=lambda x: x[1])
            
            print(f"User {user_id}:")
            print(f"  Top categories: {[f'{cat}({score:.2f})' for cat, score in top_categories if score > 0]}")
            print(f"  Price preference: {top_price[0]} ({top_price[1]:.2f})")
            print(f"  Engagement level: {state[0][16]:.2f}")
        
        conn.close()


def main():
    """Main training script with real data focus"""
    print("=== E-commerce Recommendation Model Training (Real Data) ===")
    
    # Check if we have real interaction data
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    cursor.execute('SELECT COUNT(*) FROM user_interactions')
    interaction_count = cursor.fetchone()[0]
    
    cursor.execute('SELECT COUNT(DISTINCT user_id) FROM user_interactions')
    user_count = cursor.fetchone()[0]
    conn.close()
    
    print(f"Found {interaction_count} interactions from {user_count} users")
    
    if interaction_count < 10:
        print("ERROR: Insufficient real interaction data!")
        print("Please interact with the app first to generate training data.")
        print("The system needs at least 10+ interactions to train effectively.")
        return
    
    # Initialize agent
    agent = EnhancedRecommendationAgent(
        n_products=74,
        n_categories=8, 
        state_size=20,
        action_size=4,
        learning_rate=0.001
    )
    trainer = ModelTrainer(agent)
    
    # Try to load existing model
    agent.load_model('models/recommendation_model')
    
    # Train on real data
    print("Training on real user interaction data...")
    trainer.train_on_historical_data(epochs=15, update_target_freq=50)
    
    # Save the trained model
    agent.save_model('models/recommendation_model')
    print("Model saved successfully!")
    
    # Evaluate the model
    trainer.evaluate_model()
    
    # Analyze learned preferences
    trainer.analyze_user_preferences()
    
    print("\nTraining completed! The model should now provide personalized recommendations.")
    print("Continue using the app to generate more interaction data for better recommendations.")


if __name__ == "__main__":
    main()