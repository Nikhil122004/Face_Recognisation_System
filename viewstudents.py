import sqlite3

# Connect to your database file
conn = sqlite3.connect("database.db.sql")

# Run SQL query to fetch all rows from Students table
cursor = conn.execute("SELECT * FROM Students")

print("ID | Name | Age")
print("----------------")
for row in cursor:
    print(f"{row[0]} | {row[1]} | {row[2]}")

conn.close()
