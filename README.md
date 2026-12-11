# Deep Learning Course Exercise 
# 🧠 Collaborative Filtering with Gradient Descent
### Implementing Matrix Factorization from Scratch

## 📘 Introduction

Recommender systems are one of the most practical applications of machine learning — they power movie recommendations on Netflix, product suggestions on Amazon, and playlist generation on Spotify.  
A key technique behind many of these systems is **collaborative filtering**.

---

### 🎯 The Idea

Collaborative filtering assumes that similar users tend to like similar items.  
Instead of explicitly learning about the *content* (e.g., the genre of a movie), we use **patterns in user–item interactions** (like ratings or clicks) to make predictions.

We start with a matrix of ratings:

| User | Item 1 | Item 2 | Item 3 | Item 4 |
|------|--------|--------|--------|--------|
| A    | 5      | 3      | ?      | 1      |
| B    | 4      | ?      | ?      | 1      |
| C    | 1      | 1      | ?      | 5      |
| D    | ?      | ?      | 5      | 4      |

Our goal is to **predict the missing values** (the `?` entries).

---

### ⚙️ The Model

We assume each user and each item can be represented by a vector of hidden “features” (called **latent factors**).  
For example, in a movie dataset, latent factors might represent things like *action vs. drama*, *comedy*, or *romantic themes*.

We learn two matrices:

- $P$: user feature matrix (users × k)
- $Q$: item feature matrix (items × k)

Their product approximates the rating matrix:

$$
\hat{R} = P Q^T
$$

---

### 📉 The Optimization Problem

We want to find $P$ and $Q$ that minimize the difference between the known ratings and the predicted ones:

$$
\min_{P, Q} \sum_{(u, i) \in \Omega} (R_{ui} - P_u^T Q_i)^2
$$

where $\Omega$ is the set of known ratings.

We’ll solve this minimization using **gradient descent** — iteratively updating $P$ and $Q$ to reduce the total error.


   
