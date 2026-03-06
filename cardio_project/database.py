import mysql.connector
from mysql.connector import Error
from config import Config

def get_connection():
    return mysql.connector.connect(
        host=Config.MYSQL_HOST,
        port=Config.MYSQL_PORT,
        user=Config.MYSQL_USER,
        password=Config.MYSQL_PASSWORD,
        database=Config.MYSQL_DATABASE,
        autocommit=True
    )

def init_db():
    """Create database and tables if they don't exist."""
    # First connect without selecting a database
    conn = mysql.connector.connect(
        host=Config.MYSQL_HOST,
        port=Config.MYSQL_PORT,
        user=Config.MYSQL_USER,
        password=Config.MYSQL_PASSWORD,
        autocommit=True
    )
    cur = conn.cursor()

    cur.execute(f"CREATE DATABASE IF NOT EXISTS `{Config.MYSQL_DATABASE}` "
                f"CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;")
    cur.execute(f"USE `{Config.MYSQL_DATABASE}`;")

    # Users table
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id          INT AUTO_INCREMENT PRIMARY KEY,
            username    VARCHAR(80)  NOT NULL UNIQUE,
            email       VARCHAR(120) NOT NULL UNIQUE,
            password    VARCHAR(255) NOT NULL,
            created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
        );
    """)

    # Predictions table
    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id            INT AUTO_INCREMENT PRIMARY KEY,
            user_id       INT NOT NULL,
            age           FLOAT,
            gender        INT,
            height        FLOAT,
            weight        FLOAT,
            ap_hi         INT,
            ap_lo         INT,
            cholesterol   INT,
            gluc          INT,
            smoke         INT,
            alco          INT,
            active        INT,
            bmi           FLOAT,
            model_used    VARCHAR(60),
            prediction    INT,
            probability   FLOAT,
            risk_level    VARCHAR(20),
            created_at    DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );
    """)

    cur.close()
    conn.close()
    print("✓ MySQL database & tables ready.")
