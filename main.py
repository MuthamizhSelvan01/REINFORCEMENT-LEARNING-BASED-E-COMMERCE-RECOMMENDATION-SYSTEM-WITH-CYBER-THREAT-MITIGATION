import os
import random
import smtplib
import sqlite3
import json
import numpy as np
import cv2
import face_recognition
import base64
from datetime import datetime, timedelta
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import pickle
from io import BytesIO
from PIL import Image

# Import the enhanced RL agent
try:
    from train_model import EnhancedRecommendationAgent
    USE_ENHANCED_AGENT = True
except ImportError:
    USE_ENHANCED_AGENT = False
    print("Enhanced agent not available, using basic Q-learning agent")

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this'

# Face recognition configuration
UPLOAD_FOLDER = 'face_images'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
FACE_MATCH_THRESHOLD = 0.6

# In-memory storage for liked products and cart
liked_products = {}  # {user_id: [product_ids]}
cart_products = {}   # {user_id: [product_ids]}

# Product relationships for recommendations
related_products = {
    "Smartphone": ["Wireless Charger", "Wireless Earbuds", "Smart Case"],
    "Laptop Pro": ["Wireless Mouse", "Keyboard Stand", "Laptop Bag"],
    "Wireless Headphones": ["Portable Charger", "Bluetooth Speaker", "Audio Cable"],
    "Running Shoes": ["Sports Socks", "Water Bottle", "Fitness Tracker"],
    "Coffee Maker": ["Coffee Beans", "Mug Set", "Coffee Filter"],
    "Gaming Keyboard": ["Gaming Mouse", "Mouse Pad", "Headset Stand"],
    "Smartwatch": ["Smartwatch Band", "Portable Charger", "Screen Protector"],
    "4K TV": ["Soundbar", "HDMI Cable", "TV Wall Mount"],
    "Camera": ["Memory Card", "Camera Bag", "Tripod"],
    "Book": ["Bookmark", "Reading Light", "Book Stand"],
    # Electronics category relationships
    "Electronics": ["Portable Charger", "USB Cable", "Screen Protector", "Wireless Charger"],
    # Fashion category relationships  
    "Fashion": ["Leather Wallet", "Sunglasses", "Watch", "Belt"],
    # Sports category relationships
    "Sports": ["Water Bottle", "Gym Bag", "Sports Towel", "Protein Shake"],
    # Home category relationships
    "Home": ["Storage Box", "Decorative Items", "Cleaning Supplies", "Air Freshener"],
    # Books category relationships
    "Books": ["Bookmark", "Reading Light", "Book Cover", "Notebook"],
    # Appliances category relationships
    "Appliances": ["Extension Cord", "Cleaning Kit", "Replacement Parts", "User Manual"]
}

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def encode_face_image(image_path):
    """Extract face encoding from image file"""
    try:
        image = face_recognition.load_image_file(image_path)
        face_encodings = face_recognition.face_encodings(image)
        
        if len(face_encodings) == 0:
            return None
        
        return face_encodings[0]
    except Exception as e:
        print(f"Error encoding face image: {e}")
        return None

def compare_faces(stored_encoding, captured_image_data):
    """Compare stored face encoding with captured image"""
    try:
        image_data = base64.b64decode(captured_image_data.split(',')[1])
        image = Image.open(BytesIO(image_data))
        image_np = np.array(image)
        face_encodings = face_recognition.face_encodings(image_np)
        
        if len(face_encodings) == 0:
            return False, "No face detected in the captured image"
        
        captured_encoding = face_encodings[0]
        distance = face_recognition.face_distance([stored_encoding], captured_encoding)[0]
        match = distance < FACE_MATCH_THRESHOLD
        confidence = max(0, (1 - distance) * 100)
        
        return match, f"Match confidence: {confidence:.1f}%"
        
    except Exception as e:
        print(f"Error comparing faces: {e}")
        return False, f"Error processing image: {str(e)}"

# Enhanced Database setup
def init_db():
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    
    # Users table with face authentication
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            face_image_path TEXT,
            face_encoding BLOB,
            otp_attempts INTEGER DEFAULT 0,
            blocked_until TIMESTAMP,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_login TIMESTAMP
        )
    ''')
    
    # Check if face columns exist, add them if not
    cursor.execute("PRAGMA table_info(users)")
    columns = [column[1] for column in cursor.fetchall()]
    
    if 'face_image_path' not in columns:
        cursor.execute('ALTER TABLE users ADD COLUMN face_image_path TEXT')
    if 'face_encoding' not in columns:
        cursor.execute('ALTER TABLE users ADD COLUMN face_encoding BLOB')
    
    # OTP table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS otps (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            otp_code TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            expires_at TIMESTAMP,
            used BOOLEAN DEFAULT FALSE,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    # Products table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            price REAL NOT NULL,
            category TEXT NOT NULL,
            description TEXT,
            image_url TEXT
        )
    ''')
    
    # Enhanced User interactions table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_interactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            product_id INTEGER,
            action TEXT NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            reward REAL DEFAULT 0.0,
            search_query TEXT,
            FOREIGN KEY (user_id) REFERENCES users (id),
            FOREIGN KEY (product_id) REFERENCES products (id)
        )
    ''')
    
    # Cart items table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS cart_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            quantity INTEGER DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id),
            FOREIGN KEY (product_id) REFERENCES products (id),
            UNIQUE(user_id, product_id)
        )
    ''')

    # Liked products table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS liked_products_db (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id),
            FOREIGN KEY (product_id) REFERENCES products (id),
            UNIQUE(user_id, product_id)
        )
    ''')
    # Check if search_query column exists
    cursor.execute("PRAGMA table_info(user_interactions)")
    interaction_columns = [column[1] for column in cursor.fetchall()]
    if 'search_query' not in interaction_columns:
        cursor.execute('ALTER TABLE user_interactions ADD COLUMN search_query TEXT')
    
    # Purchased products table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS purchased_products (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            product_id INTEGER,
            purchase_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id),
            FOREIGN KEY (product_id) REFERENCES products (id)
        )
    ''')
    
    # Model performance tracking
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS model_performance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            recommended_products TEXT,
            clicked_products TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            accuracy REAL,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    # Face verification logs
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS face_verification_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            success BOOLEAN NOT NULL,
            confidence REAL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            ip_address TEXT,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    # Insert sample products (keeping existing data)
    sample_products = [
    ('Laptop Pro', 1299.99, 'Electronics', 'High-performance laptop', '/static/laptop.jpg'),
    ('Wireless Headphones', 199.99, 'Electronics', 'Premium sound quality', '/static/headphones.jpg'),
    ('Running Shoes', 89.99, 'Sports', 'Comfortable running shoes', '/static/shoes.jpg'),
    ('Coffee Maker', 149.99, 'Appliances', 'Automatic coffee maker', '/static/coffee.jpg'),
    ('Book: Python Programming', 29.99, 'Books', 'Learn Python programming', '/static/book.jpg'),
    ('Smartphone', 699.99, 'Electronics', 'Latest smartphone model', '/static/phone.jpg'),
    ('Yoga Mat', 39.99, 'Sports', 'Non-slip yoga mat', '/static/yoga.jpg'),
    ('Desk Lamp', 79.99, 'Home', 'LED desk lamp', '/static/lamp.jpg'),
    ('Air Fryer', 119.99, 'Appliances', 'Crispy meals without oil', '/static/airfryer.jpg'),
    ('Bluetooth Speaker', 59.99, 'Electronics', 'Portable Bluetooth speaker', '/static/speaker.jpg'),
    ('Gaming Keyboard', 89.99, 'Electronics', 'Mechanical RGB gaming keyboard', '/static/keyboard.jpg'),
    ('Smartwatch', 249.99, 'Electronics', 'Fitness tracking smartwatch', '/static/smartwatch.jpg'),
    ('Electric Kettle', 49.99, 'Appliances', 'Fast boiling electric kettle', '/static/kettle.jpg'),
    ('Tennis Racket', 149.99, 'Sports', 'Lightweight professional racket', '/static/racket.jpg'),
    ('Fiction Novel', 19.99, 'Books', 'Bestselling fiction novel', '/static/novel.jpg'),
    ('Tablet', 399.99, 'Electronics', '10-inch high-resolution tablet', '/static/tablet.jpg'),
    ('Mountain Bike', 999.99, 'Sports', 'Durable mountain bike', '/static/bike.jpg'),
    ('Blender', 89.99, 'Appliances', 'High-speed kitchen blender', '/static/blender.jpg'),
    ('Cookware Set', 129.99, 'Home', 'Non-stick cookware set', '/static/cookware.jpg'),
    ('Portable Charger', 39.99, 'Electronics', '10,000 mAh portable charger', '/static/powerbank.jpg'),
    ('4K TV', 1199.99, 'Electronics', 'Ultra HD 55-inch television', '/static/tv.jpg'),
    ('Office Chair', 199.99, 'Home', 'Ergonomic office chair', '/static/chair.jpg'),
    ('Hair Dryer', 59.99, 'Appliances', 'Fast-drying hair dryer', '/static/hairdryer.jpg'),
    ('Basketball', 29.99, 'Sports', 'Official size basketball', '/static/basketball.jpg'),
    ('Cookbook', 24.99, 'Books', 'Healthy recipes cookbook', '/static/cookbook.jpg'),
    ('Drone', 499.99, 'Electronics', '4K camera drone', '/static/drone.jpg'),
    ('Camping Tent', 149.99, 'Sports', '4-person waterproof tent', '/static/tent.jpg'),
    ('Vacuum Cleaner', 199.99, 'Appliances', 'Bagless upright vacuum', '/static/vacuum.jpg'),
    ('Wall Clock', 39.99, 'Home', 'Modern design wall clock', '/static/clock.jpg'),
    ('Smart Door Lock', 179.99, 'Electronics', 'WiFi-enabled smart lock', '/static/doorlock.jpg'),
    ('Wireless Earbuds', 149.99, 'Electronics', 'Noise-cancelling wireless earbuds', '/static/earbuds.jpg'),
    ('Wireless Mouse', 49.99, 'Electronics', 'High-DPI wireless mouse', '/static/mouse.jpg'),
    ('Water Bottle', 19.99, 'Sports', 'Insulated stainless steel bottle', '/static/waterbottle.jpg'),
    ('Leather Wallet', 39.99, 'Fashion', 'Genuine leather bifold wallet', '/static/wallet.jpg'),
    ('Sunglasses', 89.99, 'Fashion', 'Polarized UV protection sunglasses', '/static/sunglasses.jpg')
    ]

    cursor.execute('SELECT COUNT(*) FROM products')
    if cursor.fetchone()[0] == 0:
        cursor.executemany(
            'INSERT INTO products (name, price, category, description, image_url) VALUES (?, ?, ?, ?, ?)',
            sample_products
        )
    
    conn.commit()
    conn.close()

# Enhanced Q-Learning Agent with immediate learning
class EnhancedQLearningAgent:
    def __init__(self, n_products=35, n_actions=4, learning_rate=0.3, discount_factor=0.8, epsilon=0.1):
        self.n_products = n_products
        self.n_actions = n_actions  # view, click, like, buy
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.q_table = {}
        self.user_states = {}
        
    def get_state(self, user_id, recent_interactions, include_search=True):
        """Get state using only the most recent interaction for immediate learning"""
        if not recent_interactions:
            return tuple()
        
        # Use only the last interaction for immediate response
        recent_state = tuple(recent_interactions[-1:])
        
        # Include search context if available
        if include_search and hasattr(self, 'last_search_context'):
            search_context = getattr(self, 'last_search_context', {})
            if user_id in search_context:
                search_products = search_context[user_id]
                recent_state = tuple(list(recent_state) + search_products[-2:])
        
        return recent_state
    
    def get_action(self, state, product_id):
        if state not in self.q_table:
            self.q_table[state] = {}
        if product_id not in self.q_table[state]:
            self.q_table[state][product_id] = [0.0] * self.n_actions
        
        if random.random() < self.epsilon:
            return random.randint(0, self.n_actions - 1)
        else:
            return np.argmax(self.q_table[state][product_id])
    
    def update_q_value(self, state, product_id, action, reward, next_state):
        if state not in self.q_table:
            self.q_table[state] = {}
        if product_id not in self.q_table[state]:
            self.q_table[state][product_id] = [0.0] * self.n_actions
            
        if next_state not in self.q_table:
            self.q_table[next_state] = {}
        if product_id not in self.q_table[next_state]:
            self.q_table[next_state][product_id] = [0.0] * self.n_actions
        
        # Enhanced Q-learning with immediate updates
        old_value = self.q_table[state][product_id][action]
        next_max = max(self.q_table[next_state][product_id])
        new_value = old_value + self.lr * (reward + self.gamma * next_max - old_value)
        self.q_table[state][product_id][action] = new_value

        # Track history for debugging
        if not hasattr(self, "q_history"):
            self.q_history = []
        self.q_history.append({
            "state": state,
            "product_id": product_id,
            "action": action,
            "old_value": old_value,
            "new_value": new_value,
            "reward": reward
        })

        print(f"[IMMEDIATE Q-LEARNING] State={state}, Product={product_id}, Action={action}, "
              f"Old={old_value:.3f}, New={new_value:.3f}, Reward={reward}")
    
    def get_recommendations(self, user_id, products, recent_interactions, purchased_products=None, n_recommendations=8):
        """Get recommendations excluding purchased products and including related items"""
        purchased_products = purchased_products or []
        state = self.get_state(user_id, recent_interactions)
        product_scores = []
        
        # Get related products based on recent purchases or interactions
        related_items = self.get_related_products(recent_interactions, purchased_products)
        
        for product in products:
            # Skip purchased products
            if product['id'] in purchased_products:
                continue
                
            if state in self.q_table and product['id'] in self.q_table[state]:
                score = np.mean(self.q_table[state][product['id']])
            else:
                score = random.random()
            
            # Boost score for related products
            if product['name'] in related_items or product['category'] in related_items:
                score += 0.3
                
            # Add recency boost for recent interactions
            if recent_interactions and product['id'] in recent_interactions[-3:]:
                score += 0.2
                
            product_scores.append((product, score))
        
        product_scores.sort(key=lambda x: x[1], reverse=True)
        return [p[0] for p in product_scores[:n_recommendations]]
    
    def get_related_products(self, recent_interactions, purchased_products):
        """Get related products based on interaction and purchase history"""
        related_items = []
        
        # Get product names for recent interactions
        conn = sqlite3.connect('ecommerce.db')
        cursor = conn.cursor()
        
        all_relevant_products = list(set(recent_interactions + purchased_products))
        
        for product_id in all_relevant_products[-5:]:  # Last 5 interactions/purchases
            cursor.execute('SELECT name, category FROM products WHERE id = ?', (product_id,))
            result = cursor.fetchone()
            if result:
                product_name, category = result
                if product_name in related_products:
                    related_items.extend(related_products[product_name])
                if category in related_products:
                    related_items.extend(related_products[category])
        
        conn.close()
        return list(set(related_items))
    
    def add_search_context(self, user_id, search_query, matching_product_ids):
        """Add search context to improve recommendations"""
        if not hasattr(self, 'last_search_context'):
            self.last_search_context = {}
        
        self.last_search_context[user_id] = matching_product_ids[:3]  # Keep top 3 search results
    
    def save_model(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump(self.q_table, f)
    
    def load_model(self, filepath):
        try:
            with open(filepath, 'rb') as f:
                self.q_table = pickle.load(f)
        except FileNotFoundError:
            pass

if USE_ENHANCED_AGENT:
    print("Loading Enhanced Deep RL Agent...")
    rl_agent = EnhancedRecommendationAgent()
    try:
        rl_agent.load_model('models/recommendation_model')
        print("Enhanced model loaded successfully!")
    except Exception as e:
        print(f"Could not load enhanced model: {e}")
        print("Please run 'python train_model.py' first to train the model")
else:
    print("Using Enhanced Q-Learning Agent...")
    rl_agent = EnhancedQLearningAgent()
    rl_agent.load_model('rl_model.pkl')

# Training control variables
interaction_count = 0
train_interval = 3    # Reduced for immediate learning
save_interval = 10    # Save more frequently

# Email configuration
def send_otp_email(email, otp):
    try:
        sender_email = "shopsmartofficial123@gmail.com"
        sender_password = "hbmuspjnajferiah"  # use an app password (not your Gmail login password)
        subject = "Your OTP Code"
        body = f"Your OTP is: {otp}. It will expire in 5 minutes."

        # Setup email message
        msg = MIMEMultipart()
        msg['From'] = sender_email
        msg['To'] = email
        msg['Subject'] = subject
        msg.attach(MIMEText(body, 'plain'))

        # Connect to Gmail SMTP
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, email, msg.as_string())
        server.quit()

        print(f"✅ OTP {otp} sent to {email}")
        return True
    except Exception as e:
        print(f"❌ Error sending OTP: {e}")
        return False


# Utility functions
def generate_otp():
    return str(random.randint(100000, 999999))

rl_agent = EnhancedRecommendationAgent()
rl_agent.load_model('models/recommendation_model')

@app.route('/api/recommendations', methods=['POST'])
def api_recommendations():
    data = request.get_json()
    product_ids = data.get('product_ids', [])
    user_id = session.get('user_id', 0)
    recent_interactions = get_user_interactions(user_id)
    purchased_products = get_purchased_products(user_id)
    all_products = get_all_products()
    # Use your RL agent to generate recommendations
    if hasattr(rl_agent, 'get_recommendations'):
        recommendations = rl_agent.get_recommendations(
            user_id, all_products, recent_interactions, purchased_products, n_recommendations=4
        )
    else:
        recommendations = []
    return jsonify(recommendations)

def get_user_by_email(email):
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM users WHERE email = ?', (email,))
    user = cursor.fetchone()
    conn.close()
    return user

def get_user_interactions(user_id, limit=10):
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    cursor.execute('''
        SELECT product_id FROM user_interactions 
        WHERE user_id = ? 
        ORDER BY timestamp DESC 
        LIMIT ?
    ''', (user_id, limit))
    interactions = [row[0] for row in cursor.fetchall()]
    conn.close()
    return interactions

def get_purchased_products(user_id):
    """Get list of purchased product IDs for a user"""
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    cursor.execute('SELECT product_id FROM purchased_products WHERE user_id = ?', (user_id,))
    purchased = [row[0] for row in cursor.fetchall()]
    conn.close()
    return purchased

def get_all_products():
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM products')
    products = []
    for row in cursor.fetchall():
        products.append({
            'id': row[0],
            'name': row[1],
            'price': row[2],
            'category': row[3],
            'description': row[4],
            'image_url': row[5]
        })
    conn.close()
    return products

def get_products_by_ids(product_ids):
    """Get products by their IDs"""
    if not product_ids:
        return []
        
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    placeholders = ','.join('?' * len(product_ids))
    cursor.execute(f'SELECT * FROM products WHERE id IN ({placeholders})', product_ids)
    products = []
    for row in cursor.fetchall():
        products.append({
            'id': row[0],
            'name': row[1],
            'price': row[2],
            'category': row[3],
            'description': row[4],
            'image_url': row[5]
        })
    conn.close()
    return products

def log_face_verification(user_id, success, confidence, ip_address):
    """Log face verification attempts"""
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO face_verification_logs (user_id, success, confidence, ip_address)
        VALUES (?, ?, ?, ?)
    ''', (user_id, success, confidence, ip_address))
    conn.commit()
    conn.close()

def log_model_performance(user_id, recommended_products, clicked_products):
    """Log model performance for analysis"""
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    
    accuracy = 0.0
    if recommended_products and clicked_products:
        hits = len(set(recommended_products) & set(clicked_products))
        accuracy = hits / len(recommended_products)
    
    cursor.execute('''
        INSERT INTO model_performance 
        (user_id, recommended_products, clicked_products, accuracy)
        VALUES (?, ?, ?, ?)
    ''', (user_id, json.dumps(recommended_products), json.dumps(clicked_products), accuracy))
    
    conn.commit()
    conn.close()

def load_user_cart(user_id):
    """Load cart items from database for a user"""
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    cursor.execute('''
        SELECT product_id, quantity FROM cart_items 
        WHERE user_id = ?
        ORDER BY created_at DESC
    ''', (user_id,))
    cart_data = cursor.fetchall()
    conn.close()
    return {product_id: quantity for product_id, quantity in cart_data}

def load_user_likes(user_id):
    """Load liked products from database for a user"""
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    cursor.execute('''
        SELECT product_id FROM liked_products_db 
        WHERE user_id = ?
        ORDER BY created_at DESC
    ''', (user_id,))
    liked_data = [row[0] for row in cursor.fetchall()]
    conn.close()
    return liked_data

def save_cart_item(user_id, product_id, quantity=1):
    """Save cart item to database"""
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    cursor.execute('''
        INSERT OR REPLACE INTO cart_items (user_id, product_id, quantity)
        VALUES (?, ?, ?)
    ''', (user_id, product_id, quantity))
    conn.commit()
    conn.close()

def remove_cart_item(user_id, product_id):
    """Remove cart item from database"""
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    cursor.execute('''
        DELETE FROM cart_items WHERE user_id = ? AND product_id = ?
    ''', (user_id, product_id))
    conn.commit()
    conn.close()

def save_liked_product(user_id, product_id):
    """Save liked product to database"""
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    cursor.execute('''
        INSERT OR IGNORE INTO liked_products_db (user_id, product_id)
        VALUES (?, ?)
    ''', (user_id, product_id))
    conn.commit()
    conn.close()

def remove_liked_product(user_id, product_id):
    """Remove liked product from database"""
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    cursor.execute('''
        DELETE FROM liked_products_db WHERE user_id = ? AND product_id = ?
    ''', (user_id, product_id))
    conn.commit()
    conn.close()

def clear_user_cart(user_id):
    """Clear all cart items for a user"""
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    cursor.execute('DELETE FROM cart_items WHERE user_id = ?', (user_id,))
    conn.commit()
    conn.close()

def get_cart_products_with_quantities(user_id):
    """Get cart products with their quantities"""
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    cursor.execute('''
        SELECT p.*, c.quantity FROM products p
        JOIN cart_items c ON p.id = c.product_id
        WHERE c.user_id = ?
        ORDER BY c.created_at DESC
    ''', (user_id,))
    
    products = []
    for row in cursor.fetchall():
        products.append({
            'id': row[0],
            'name': row[1],
            'price': row[2],
            'category': row[3],
            'description': row[4],
            'image_url': row[5],
            'quantity': row[6]
        })
    conn.close()
    return products

@app.route('/update_cart_quantity', methods=['POST'])
def update_cart_quantity():
    if not session.get('logged_in'):
        return jsonify({'status': 'error', 'message': 'Not logged in'})
    
    user_id = session['user_id']
    data = request.get_json()
    product_id = int(data['product_id'])
    quantity = int(data['quantity'])
    
    if quantity <= 0:
        remove_cart_item(user_id, product_id)
        if user_id in cart_products and product_id in cart_products[user_id]:
            cart_products[user_id].remove(product_id)
        message = 'Item removed from cart'
    else:
        save_cart_item(user_id, product_id, quantity)
        message = f'Quantity updated to {quantity}'
    
    return jsonify({
        'status': 'success',
        'message': message,
        'cart_count': len(load_user_cart(user_id))
    })

@app.route('/remove_from_cart', methods=['POST'])
def remove_from_cart():
    if not session.get('logged_in'):
        return jsonify({'status': 'error', 'message': 'Not logged in'})
    
    user_id = session['user_id']
    data = request.get_json()
    product_id = int(data['product_id'])
    
    remove_cart_item(user_id, product_id)
    
    if user_id in cart_products and product_id in cart_products[user_id]:
        cart_products[user_id].remove(product_id)
    
    return jsonify({
        'status': 'success',
        'message': 'Item removed from cart',
        'cart_count': len(load_user_cart(user_id))
    })

@app.route('/clear_cart', methods=['POST'])
def clear_cart():
    if not session.get('logged_in'):
        return jsonify({'status': 'error', 'message': 'Not logged in'})
    
    user_id = session['user_id']
    clear_user_cart(user_id)
    
    if user_id in cart_products:
        cart_products[user_id] = []
    
    return jsonify({
        'status': 'success',
        'message': 'Cart cleared successfully'
    })

# Routes
@app.route('/')
def index():
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        user = get_user_by_email(email)
        
        if not user:
            flash('User not found. Please register first.', 'error')
            return render_template('login.html')
        
        # Check if user is blocked
        if user[6]:
            blocked_until = datetime.fromisoformat(user[6])
            if datetime.now() < blocked_until:
                flash('Account temporarily blocked. Try again later.', 'error')
                return render_template('login.html')
        
        # Generate and send OTP
        otp = generate_otp()
        conn = sqlite3.connect('ecommerce.db')
        cursor = conn.cursor()
        
        expires_at = datetime.now() + timedelta(minutes=5)
        cursor.execute('''
            INSERT INTO otps (user_id, otp_code, expires_at) 
            VALUES (?, ?, ?)
        ''', (user[0], otp, expires_at))
        conn.commit()
        conn.close()
        
        send_otp_email(email, otp)
        session['user_email'] = email
        session['user_id'] = user[0]
        
        flash('OTP sent to your email!', 'info')
        return redirect(url_for('verify_otp'))
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        email = request.form['email']
        username = request.form['username']
        password = request.form['password']
        
        if 'face_image' not in request.files:
            flash('Please upload a face image for registration.', 'error')
            return render_template('register.html')
        
        face_file = request.files['face_image']
        if face_file.filename == '':
            flash('Please select a face image.', 'error')
            return render_template('register.html')
        
        if not allowed_file(face_file.filename):
            flash('Invalid file type. Please upload JPG, JPEG, or PNG.', 'error')
            return render_template('register.html')
        
        conn = sqlite3.connect('ecommerce.db')
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM users WHERE email = ? OR username = ?', (email, username))
        if cursor.fetchone():
            flash('User already exists!', 'error')
            conn.close()
            return render_template('register.html')
        
        filename = secure_filename(f"{username}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
        face_image_path = os.path.join(UPLOAD_FOLDER, filename)
        face_file.save(face_image_path)
        
        face_encoding = encode_face_image(face_image_path)
        
        if face_encoding is None:
            os.remove(face_image_path)
            flash('No face detected in the uploaded image. Please upload a clear face image.', 'error')
            conn.close()
            return render_template('register.html')
        
        password_hash = generate_password_hash(password)
        face_encoding_blob = pickle.dumps(face_encoding)
        
        cursor.execute('''
            INSERT INTO users (email, username, password_hash, face_image_path, face_encoding) 
            VALUES (?, ?, ?, ?, ?)
        ''', (email, username, password_hash, face_image_path, face_encoding_blob))
        conn.commit()
        conn.close()
        
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/verify_otp', methods=['GET', 'POST'])
def verify_otp():
    if 'user_email' not in session:
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        entered_otp = request.form['otp']
        user_id = session['user_id']
        
        conn = sqlite3.connect('ecommerce.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM otps 
            WHERE user_id = ? AND used = FALSE 
            ORDER BY created_at DESC 
            LIMIT 1
        ''', (user_id,))
        otp_record = cursor.fetchone()
        
        if not otp_record:
            flash('No valid OTP found!', 'error')
            conn.close()
            return render_template('verify_otp.html')
        
        expires_at = datetime.fromisoformat(otp_record[4])
        if datetime.now() > expires_at:
            flash('OTP expired!', 'error')
            conn.close()
            return render_template('verify_otp.html')
        
        if entered_otp == otp_record[2]:
            cursor.execute('UPDATE otps SET used = TRUE WHERE id = ?', (otp_record[0],))
            cursor.execute('UPDATE users SET otp_attempts = 0 WHERE id = ?', (user_id,))
            conn.commit()
            conn.close()
            
            session['otp_verified'] = True
            flash('OTP verified! Please complete face recognition.', 'success')
            return redirect(url_for('face_lock'))
        else:
            cursor.execute('SELECT otp_attempts FROM users WHERE id = ?', (user_id,))
            attempts = cursor.fetchone()[0]
            attempts += 1
            
            if attempts >= 3:
                blocked_until = datetime.now() + timedelta(minutes=30)
                cursor.execute('''
                    UPDATE users SET otp_attempts = ?, blocked_until = ? 
                    WHERE id = ?
                ''', (attempts, blocked_until, user_id))
                flash('Too many failed attempts. Account blocked for 30 minutes.', 'error')
            else:
                cursor.execute('UPDATE users SET otp_attempts = ? WHERE id = ?', (attempts, user_id))
                flash(f'Wrong OTP! {3-attempts} attempts remaining.', 'error')
            
            conn.commit()
            conn.close()
    
    return render_template('verify_otp.html')

@app.route('/face_lock')
def face_lock():
    if not session.get('otp_verified') or not session.get('user_id'):
        flash('Please complete OTP verification first.', 'error')
        return redirect(url_for('login'))
    
    return render_template('face_lock.html')

@app.route('/verify_face', methods=['POST'])
def verify_face():
    if not session.get('otp_verified') or not session.get('user_id'):
        return jsonify({'success': False, 'message': 'Unauthorized access'})
    
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'success': False, 'message': 'No image data received'})
        
        user_id = session['user_id']
        captured_image = data['image']
        
        conn = sqlite3.connect('ecommerce.db')
        cursor = conn.cursor()
        cursor.execute('SELECT face_encoding FROM users WHERE id = ?', (user_id,))
        result = cursor.fetchone()
        
        if not result or not result[0]:
            conn.close()
            return jsonify({'success': False, 'message': 'No face data found for this user'})
        
        stored_encoding = pickle.loads(result[0])
        is_match, message = compare_faces(stored_encoding, captured_image)
        
        confidence = 0.0
        if "confidence:" in message:
            try:
                confidence = float(message.split("confidence: ")[1].split("%")[0])
            except:
                confidence = 0.0
        
        client_ip = request.environ.get('HTTP_X_REAL_IP', request.remote_addr)
        log_face_verification(user_id, is_match, confidence, client_ip)
        
        if is_match:
            cursor.execute('UPDATE users SET last_login = ? WHERE id = ?', 
                         (datetime.now(), user_id))
            conn.commit()
            conn.close()
            
            # LOAD USER DATA FROM DATABASE
            liked_products[user_id] = load_user_likes(user_id)
            cart_products[user_id] = list(load_user_cart(user_id).keys())
            
            session.pop('otp_verified', None)
            session['logged_in'] = True
            
            return jsonify({
                'success': True, 
                'message': 'Face recognition successful! Redirecting...',
                'confidence': confidence,
                'redirect': url_for('products')
            })
        else:
            conn.close()
            return jsonify({
                'success': False, 
                'message': f'Face recognition failed. {message}',
                'confidence': confidence,
                'retry': True
            })
    
    except Exception as e:
        print(f"Face verification error: {e}")
        return jsonify({'success': False, 'message': 'An error occurred during verification'})

# Enhanced Products Route with Search Support
@app.route('/products')
def products():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    
    user_id = session['user_id']
    
    # Initialize user lists if not exist
    if user_id not in liked_products:
        liked_products[user_id] = []
    if user_id not in cart_products:
        cart_products[user_id] = []
    
    # Get search and filter parameters
    search_query = request.args.get('search', '').lower().strip()
    category_filter = request.args.get('category', 'all')
    
    # Get all products
    all_products = get_all_products()
    
    # Apply search filter and record search interaction
    if search_query:
        matching_products = []
        matching_product_ids = []
        
        for p in all_products:
            if (search_query in p['name'].lower() or 
                search_query in p['category'].lower() or 
                search_query in p['description'].lower()):
                matching_products.append(p)
                matching_product_ids.append(p['id'])
        
        all_products = matching_products
        
        # Record search as an interaction with reward
        if matching_product_ids:
            search_reward = 0.5 + (0.1 * min(len(matching_product_ids), 5))
            record_search_interaction(user_id, search_query, matching_product_ids[0], search_reward)
    
    # Apply category filter
    if category_filter != 'all':
        all_products = [p for p in all_products if p['category'] == category_filter]
    
    # Get recommendations using the enhanced agent
    recent_interactions = get_user_interactions(user_id)
    purchased_products = get_purchased_products(user_id)
    
    # Enhanced recommendation logic
    if not recent_interactions:
        # Cold start - get trending products excluding purchased ones
        conn = sqlite3.connect('ecommerce.db')
        cursor = conn.cursor()
        cursor.execute('''
            SELECT p.* FROM products p
            LEFT JOIN user_interactions ui ON p.id = ui.product_id
            WHERE p.id NOT IN (
                SELECT COALESCE(pp.product_id, 0) FROM purchased_products pp WHERE pp.user_id = ?
            )
            GROUP BY p.id
            ORDER BY COUNT(ui.id) DESC, RANDOM()
            LIMIT 8
        ''', (user_id,))
        trending_products = [{
            'id': row[0], 'name': row[1], 'price': row[2],
            'category': row[3], 'description': row[4], 'image_url': row[5]
        } for row in cursor.fetchall()]
        conn.close()
        recommended_products = trending_products
        
        print(f"[COLD START] User {user_id}: Showing trending products")
    else:
        # Use RL agent for personalized recommendations
        if USE_ENHANCED_AGENT:
            print(f"[ENHANCED RL] Getting recommendations for user {user_id}")
            recommended_products = rl_agent.get_recommendations(user_id, get_all_products(), 8)
        else:
            print(f"[Q-LEARNING] Getting recommendations for user {user_id}")
            recommended_products = rl_agent.get_recommendations(
                user_id, get_all_products(), recent_interactions, purchased_products, n_recommendations=8
            )
    
    # Store current recommendations for tracking
    session['current_recommendations'] = [p['id'] for p in recommended_products]
    
    print(f"[RECOMMENDATIONS] User {user_id} recommended: {[p['name'] for p in recommended_products[:3]]}")
    
    return render_template('enhanced_products.html', 
                         products=all_products,
                         recommendations=recommended_products,
                         search_query=search_query,
                         category_filter=category_filter,
                         liked_products=liked_products.get(user_id, []),
                         cart_count=len(cart_products.get(user_id, [])))
# New Route: Liked Products Page
@app.route('/liked')
def liked():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    
    user_id = session['user_id']
    user_liked = liked_products.get(user_id, [])
    
    if not user_liked:
        flash('No liked products yet. Start exploring and like products you love!', 'info')
        return redirect(url_for('products'))
    
    liked_items = get_products_by_ids(user_liked)
    
    return render_template('liked_products.html', 
                         products=liked_items,
                         total_liked=len(liked_items))

# New Route: Cart Page
@app.route('/cart')
def cart():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    
    user_id = session['user_id']
    
    # Get cart items with quantities from database
    cart_items = get_cart_products_with_quantities(user_id)
    
    if not cart_items:
        flash('Your cart is empty. Add some products to get started!', 'info')
        return redirect(url_for('products'))
    
    # Calculate total price considering quantities
    total_price = sum(product['price'] * product['quantity'] for product in cart_items)
    total_items = sum(product['quantity'] for product in cart_items)
    
    return render_template('cart.html', 
                         products=cart_items,
                         total_price=total_price,
                         total_items=total_items)

# New Route: Purchase Products
@app.route('/purchase', methods=['POST'])
def purchase():
    if not session.get('logged_in'):
        return jsonify({'status': 'error', 'message': 'Not logged in'})
    
    user_id = session['user_id']
    data = request.get_json()
    
    if 'product_ids' not in data:
        return jsonify({'status': 'error', 'message': 'No products specified'})
    
    product_ids = data['product_ids']
    
    if not product_ids:
        return jsonify({'status': 'error', 'message': 'No products to purchase'})
    
    # Record purchases in database
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    
    for product_id in product_ids:
        # Record purchase
        cursor.execute('''
            INSERT INTO purchased_products (user_id, product_id)
            VALUES (?, ?)
        ''', (user_id, product_id))
        
        # Record as 'buy' interaction with high reward
        buy_reward = 2.0
        cursor.execute('''
            INSERT INTO user_interactions (user_id, product_id, action, reward)
            VALUES (?, ?, ?, ?)
        ''', (user_id, product_id, 'buy', buy_reward))
        
        # Update RL agent immediately
        update_rl_agent_immediately(user_id, product_id, 'buy', buy_reward)
    
    conn.commit()
    conn.close()
    
    # Clear cart after purchase - BOTH in memory and database
    clear_user_cart(user_id)
    if user_id in cart_products:
        cart_products[user_id] = []
    
    return jsonify({
        'status': 'success',
        'message': f'Successfully purchased {len(product_ids)} items!',
        'purchased_count': len(product_ids)
    })

# Search Route with Intelligence
@app.route('/search')
def search_products():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    
    query = request.args.get('q', '').strip()
    
    if not query:
        return redirect(url_for('products'))
    
    # Redirect to products page with search parameter
    return redirect(url_for('products', search=query))

@app.route('/search_suggestions')
def search_suggestions():
    if not session.get('logged_in'):
        return jsonify([])
    
    query = request.args.get('q', '').lower().strip()
    if len(query) < 2:
        return jsonify([])
    
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    cursor.execute('''
        SELECT DISTINCT name FROM products 
        WHERE LOWER(name) LIKE ? 
        OR LOWER(category) LIKE ?
        LIMIT 10
    ''', (f'%{query}%', f'%{query}%'))
    
    suggestions = [row[0] for row in cursor.fetchall()]
    conn.close()
    
    return jsonify(suggestions)

# Enhanced Product Action Route
@app.route('/product_action', methods=['POST'])
def product_action():
    if not session.get('logged_in'):
        return jsonify({'status': 'error', 'message': 'Not logged in'})
    
    user_id = session['user_id']
    product_id = int(request.json['product_id'])
    action = request.json['action']  # 'view', 'click', 'like', 'cart'
    
    # Initialize user lists if not exist
    if user_id not in liked_products:
        liked_products[user_id] = load_user_likes(user_id)
    if user_id not in cart_products:
        cart_products[user_id] = list(load_user_cart(user_id).keys())
    
    # Enhanced reward calculation
    base_rewards = {
        'view': 0.1,
        'click': 0.7,
        'like': 1.2,
        'cart': 1.5,
        'buy': 2.0
    }
    reward = base_rewards.get(action, 0)
    
    # Handle specific actions
    if action == 'like':
        if product_id not in liked_products[user_id]:
            liked_products[user_id].append(product_id)
            save_liked_product(user_id, product_id)  # Save to database
            message = 'Added to favorites!'
        else:
            liked_products[user_id].remove(product_id)
            remove_liked_product(user_id, product_id)  # Remove from database
            reward = -0.3
            message = 'Removed from favorites!'
            
    elif action == 'cart':
        if product_id not in cart_products[user_id]:
            cart_products[user_id].append(product_id)
            save_cart_item(user_id, product_id)  # Save to database
            message = 'Added to cart!'
        else:
            message = 'Already in cart!'
            reward = 0.3
    else:
        message = f'Action {action} recorded successfully!'
    
    # Bonus rewards logic (unchanged)
    if 'current_recommendations' in session:
        if product_id in session['current_recommendations']:
            reward += 0.3
    reward += 0.1
    
    # Store interaction in database (unchanged)
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO user_interactions (user_id, product_id, action, reward) 
        VALUES (?, ?, ?, ?)
    ''', (user_id, product_id, action, reward))
    conn.commit()
    conn.close()
    
    # Immediate RL agent update (unchanged)
    update_rl_agent_immediately(user_id, product_id, action, reward)
    
    return jsonify({
        'status': 'success', 
        'message': message,
        'reward': reward,
        'cart_count': len(cart_products.get(user_id, [])),
        'liked_count': len(liked_products.get(user_id, []))
    })
# Helper Functions
def record_search_interaction(user_id, search_query, product_id, reward):
    """Record search as an interaction for RL training"""
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO user_interactions (user_id, product_id, action, reward, search_query) 
        VALUES (?, ?, ?, ?, ?)
    ''', (user_id, product_id, 'search', reward, search_query))
    conn.commit()
    conn.close()
    
    # Update RL agent with search context
    update_rl_agent_immediately(user_id, product_id, 'search', reward)

def update_rl_agent_immediately(user_id, product_id, action, reward):
    """Immediately update RL agent for fast learning"""
    global interaction_count
    interaction_count += 1

    if USE_ENHANCED_AGENT:
        # Get current state
        current_state = rl_agent.get_state_vector(user_id)
        
        # Map actions to indices
        action_idx = {'view': 0, 'click': 1, 'like': 2, 'cart': 3, 'buy': 3, 'search': 1}.get(action, 0)
        
        # For immediate learning, use current state as next state (simplified)
        next_state = current_state
        
        # Store experience
        rl_agent.remember(current_state, action_idx, reward, next_state, False)

        # Train more frequently for immediate learning
        if interaction_count % 5 == 0:  # Train every 5 interactions
            print(f"[ENHANCED TRAINING] Training after {interaction_count} interactions...")
            loss = rl_agent.replay(batch_size=16)
            if loss:
                print(f"[ENHANCED TRAINING] Training loss: {loss:.4f}")

        # Save model every 20 interactions
        if interaction_count % 20 == 0:
            try:
                rl_agent.save_model('models/recommendation_model')
                print("[ENHANCED TRAINING] Model saved successfully!")
            except Exception as e:
                print(f"[ENHANCED TRAINING] Error saving model: {e}")
    else:
        # Keep existing Q-learning logic
        recent_interactions = get_user_interactions(user_id)
        
        if not recent_interactions:
            state = tuple()
            new_state = (product_id,)
        else:
            state = rl_agent.get_state(user_id, recent_interactions[1:])
            new_state = rl_agent.get_state(user_id, recent_interactions)

        action_idx = {'view': 0, 'click': 1, 'like': 2, 'cart': 3, 'buy': 3, 'search': 1}.get(action, 1)
        rl_agent.update_q_value(state, product_id, action_idx, reward, new_state)
        
        print(f"[Q-LEARNING] Updated for product {product_id}, action {action}, reward {reward}")
        rl_agent.save_model('rl_model.pkl')

# API Routes for debugging
@app.route('/qtable')
def view_qtable():
    try:
        formatted = []
        count = 0
        for state_key, prod_dict in rl_agent.q_table.items():
            for product_id, actions in prod_dict.items():
                formatted.append({
                    "state": str(state_key),
                    "product_id": product_id,
                    "Q_view": round(actions[0], 3),
                    "Q_click": round(actions[1], 3),
                    "Q_like": round(actions[2], 3),
                    "Q_buy": round(actions[3], 3) if len(actions) > 3 else 0
                })
                count += 1
                if count >= 30:
                    break
            if count >= 30:
                break
        return jsonify(formatted)
    except Exception as e:
        return jsonify({"error": str(e)})

@app.route("/q_history")
def get_q_history():
    if hasattr(rl_agent, "q_history"):
        return jsonify(rl_agent.q_history[-50:])
    return jsonify({"message": "No history yet"})

@app.route('/user_stats')
def user_stats():
    if not session.get('logged_in'):
        return jsonify({'error': 'Not logged in'})
    
    user_id = session['user_id']
    
    # Get counts from database
    cart_count = len(load_user_cart(user_id))
    liked_count = len(load_user_likes(user_id))
    
    stats = {
        'liked_count': liked_count,
        'cart_count': cart_count,
        'purchased_count': len(get_purchased_products(user_id)),
        'interactions_count': len(get_user_interactions(user_id, 100))
    }
    
    return jsonify(stats)

@app.route('/trending_products')
def trending_products():
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT p.*, COUNT(ui.id) as interaction_count
        FROM products p
        LEFT JOIN user_interactions ui ON p.id = ui.product_id
        WHERE ui.timestamp > datetime('now', '-7 days')
        GROUP BY p.id
        ORDER BY interaction_count DESC
        LIMIT 10
    ''')
    
    trending = []
    for row in cursor.fetchall():
        trending.append({
            'id': row[0],
            'name': row[1],
            'price': row[2],
            'category': row[3],
            'description': row[4],
            'image_url': row[5],
            'interaction_count': row[6]
        })
    
    conn.close()
    return jsonify(trending)

@app.route('/model_stats')
def model_stats():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    
    conn = sqlite3.connect('ecommerce.db')
    cursor = conn.cursor()
    
    # Overall model performance
    cursor.execute('''
        SELECT AVG(accuracy), COUNT(*) FROM model_performance
        WHERE timestamp > datetime('now', '-7 days')
    ''')
    avg_accuracy, total_sessions = cursor.fetchone()
    
    # User-specific stats
    user_id = session['user_id']
    cursor.execute('''
        SELECT AVG(accuracy), COUNT(*) FROM model_performance
        WHERE user_id = ? AND timestamp > datetime('now', '-7 days')
    ''', (user_id,))
    user_accuracy, user_sessions = cursor.fetchone()
    
    # Interaction counts by action
    cursor.execute('''
        SELECT action, COUNT(*) FROM user_interactions
        WHERE user_id = ? AND timestamp > datetime('now', '-7 days')
        GROUP BY action
    ''', (user_id,))
    action_counts = dict(cursor.fetchall())
    
    conn.close()
    
    stats = {
        'overall_accuracy': avg_accuracy or 0,
        'total_sessions': total_sessions or 0,
        'user_accuracy': user_accuracy or 0,
        'user_sessions': user_sessions or 0,
        'action_counts': action_counts,
        'model_type': 'Enhanced Deep RL' if USE_ENHANCED_AGENT else 'Enhanced Q-Learning',
        'epsilon': getattr(rl_agent, 'epsilon', 'N/A'),
        'interaction_count': interaction_count,
        'immediate_learning': True
    }
    
    return jsonify(stats)

@app.route('/logout')
def logout():
    if 'current_recommendations' in session and 'user_id' in session:
        user_id = session['user_id']
        recommended_products = session.get('current_recommendations', [])
        
        conn = sqlite3.connect('ecommerce.db')
        cursor = conn.cursor()
        cursor.execute('''
            SELECT DISTINCT product_id FROM user_interactions
            WHERE user_id = ? AND timestamp > datetime('now', '-1 hour')
            AND action IN ('click', 'like', 'cart')
        ''', (user_id,))
        clicked_products = [row[0] for row in cursor.fetchall()]
        conn.close()
        
        log_model_performance(user_id, recommended_products, clicked_products)
    
    session.clear()
    flash('Logged out successfully!', 'info')
    return redirect(url_for('login'))

@app.route('/debug/user_state/<int:user_id>')
def debug_user_state(user_id):
    """Debug route to view user state vector"""
    if not session.get('logged_in'):
        return jsonify({'error': 'Not logged in'})
    
    if USE_ENHANCED_AGENT:
        try:
            state = rl_agent.get_state_vector(user_id)
            state_breakdown = {
                'user_id': user_id,
                'state_vector': state.tolist()[0],
                'recent_interactions': state[0][:5].tolist(),
                'category_preferences': state[0][5:13].tolist(),
                'price_preferences': {
                    'low_price': state[0][13],
                    'medium_price': state[0][14], 
                    'high_price': state[0][15]
                },
                'engagement_metrics': {
                    'total_interactions': state[0][16],
                    'avg_reward': state[0][17],
                    'recency': state[0][18],
                    'recent_purchases': state[0][19]
                },
                'categories': list(rl_agent.category_mappings.keys()),
                'epsilon': rl_agent.epsilon
            }
            return jsonify(state_breakdown)
        except Exception as e:
            return jsonify({'error': f'Error getting state: {str(e)}'})
    else:
        return jsonify({'error': 'Enhanced agent not available'})

@app.route('/debug/training_stats')
def debug_training_stats():
    """View recent training statistics"""
    if not session.get('logged_in'):
        return jsonify({'error': 'Not logged in'})
    
    if USE_ENHANCED_AGENT:
        history = rl_agent.training_history
        stats = {
            'memory_size': len(rl_agent.memory),
            'epsilon': rl_agent.epsilon,
            'recent_losses': history['loss'][-10:] if history['loss'] else [],
            'recent_rewards': history['rewards'][-5:] if history['rewards'] else [],
            'total_training_episodes': len(history['loss']),
            'model_type': 'Enhanced Deep RL'
        }
        return jsonify(stats)
    else:
        q_table_size = sum(len(products) for products in rl_agent.q_table.values())
        return jsonify({
            'q_table_size': q_table_size,
            'epsilon': getattr(rl_agent, 'epsilon', 'N/A'),
            'model_type': 'Enhanced Q-Learning'
        })

@app.route('/debug/train_now', methods=['POST'])
def debug_train_now():
    """Manually trigger a training session"""
    if not session.get('logged_in'):
        return jsonify({'error': 'Not logged in'})
    
    if USE_ENHANCED_AGENT and len(rl_agent.memory) >= rl_agent.batch_size:
        try:
            loss = rl_agent.replay(batch_size=32)
            rl_agent.save_model('models/recommendation_model')
            
            return jsonify({
                'status': 'success',
                'message': f'Training completed with loss: {loss:.4f}',
                'memory_size': len(rl_agent.memory),
                'epsilon': rl_agent.epsilon
            })
        except Exception as e:
            return jsonify({
                'status': 'error',
                'message': f'Training failed: {str(e)}'
            })
    else:
        return jsonify({
            'status': 'error',
            'message': 'Insufficient training data or enhanced agent not available',
            'memory_size': len(rl_agent.memory) if USE_ENHANCED_AGENT else 0
        })


if __name__ == '__main__':
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Initialize database
    init_db()
    
    print(f"Starting Enhanced E-commerce App with {'Enhanced Deep RL' if USE_ENHANCED_AGENT else 'Enhanced Q-Learning'} Agent")
    print("Features enabled:")
    print("- ❤️ Liked Products Management")
    print("- 🛒 Shopping Cart")
    print("- 🚫 No Repeat Recommendations for Purchased Items")
    print("- 🔗 Related Product Suggestions")
    print("- ⚡ Immediate Learning & Updates")
    print("- 🔍 Search Behavior Training")
    app.run(debug=True)