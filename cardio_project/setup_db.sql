-- ============================================================
--  CardioAI — MySQL Database Setup
--  Run this ONCE before starting the app:
--  mysql -u root -p < setup_db.sql
-- ============================================================

CREATE DATABASE IF NOT EXISTS cardio_db
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE cardio_db;

-- Users table
CREATE TABLE IF NOT EXISTS users (
  id         INT AUTO_INCREMENT PRIMARY KEY,
  username   VARCHAR(80)  NOT NULL UNIQUE,
  email      VARCHAR(120) NOT NULL UNIQUE,
  password   VARCHAR(255) NOT NULL,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Predictions table
CREATE TABLE IF NOT EXISTS predictions (
  id           INT AUTO_INCREMENT PRIMARY KEY,
  user_id      INT NOT NULL,
  age          FLOAT,
  gender       INT,
  height       FLOAT,
  weight       FLOAT,
  ap_hi        INT,
  ap_lo        INT,
  cholesterol  INT,
  gluc         INT,
  smoke        INT,
  alco         INT,
  active       INT,
  bmi          FLOAT,
  model_used   VARCHAR(60),
  prediction   INT,
  probability  FLOAT,
  risk_level   VARCHAR(20),
  created_at   DATETIME DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

SELECT 'Database setup complete!' AS Status;
