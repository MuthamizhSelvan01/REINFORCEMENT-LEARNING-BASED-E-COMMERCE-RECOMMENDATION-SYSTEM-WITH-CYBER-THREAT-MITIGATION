import sqlite3

conn = sqlite3.connect('ecommerce.db')
cursor = conn.cursor()

# Delete all user interaction data except for user 1, 2, and 3
cursor.execute("DELETE FROM user_interactions WHERE user_id NOT IN (1, 2, 3);")
conn.commit()

# Verify remaining user IDs
cursor.execute("SELECT DISTINCT user_id FROM user_interactions;")
users = cursor.fetchall()
print("Remaining users in database:")
for user in users:
    print(user[0])

conn.close()
