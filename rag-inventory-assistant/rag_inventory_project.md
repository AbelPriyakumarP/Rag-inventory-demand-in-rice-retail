
# RAG-Based Inventory Demand Intelligence Assistant

## 1. Introduction

In the rapidly evolving landscape of retail and supply chain management, businesses face a constant challenge: keeping up with **high demand inventory** while ensuring efficiency and customer satisfaction. Traditional systems provide static dashboards and reports, but modern enterprises require **conversational AI assistants** that can **answer inventory-related queries dynamically** using company data.

This project proposes the development of a **Retrieval-Augmented Generation (RAG) based AI Assistant** for inventory demand analysis. The assistant will combine **large language models (LLMs)** with a **vector database** storing knowledge derived from the provided dataset: *High Demand Inventory Dataset*. Users will be able to ask natural language queries such as:

- *“Which product category has the highest demand score in the last quarter?”*  
- *“Show me the top 10 products by restocking frequency.”*  
- *“How many times was Product_40 restocked in 2024?”*  
- *“What is the trend of demand score for Aashirvaad brand products?”*  

The assistant will retrieve relevant product information and generate **precise, context-aware answers**.

---

## 2. Dataset Overview

The dataset contains **5000 rows and 11 features**, representing product-level inventory and sales activity. Below are the key columns:

- **product_id** – Unique identifier for each product.  
- **product_name** – Name of the product (e.g., Product_40).  
- **category** – Product category (Spices, Pulses, etc.).  
- **brand** – Brand name (e.g., Aashirvaad, 24 Mantra).  
- **stock_in_date** – Date when stock was recorded or replenished.  
- **initial_stock** – Initial stock available when entered into the system.  
- **quantity_sold** – Units sold during the period.  
- **times_restocked** – Number of restocking events.  
- **quantity_restocked** – Total restocked quantity.  
- **total_volume_moved** – Total units sold plus restocked movements.  
- **demand_score** – Indicator of product demand, derived from sales and movement.

### Dataset Characteristics
- Covers **100 unique products** across **3 categories** and **5 brands**.  
- Includes **temporal data** (`stock_in_date`) for demand trend analysis.  
- Contains both **quantitative** (sales, stock) and **categorical** (brand, category) features.  
- Suitable for **query answering, demand forecasting, and trend analysis**.

---

## 3. Problem Statement

Businesses often struggle to interpret large inventory datasets efficiently. While dashboards exist, they are rigid and require manual configuration. Employees and managers may have ad-hoc queries that are not supported by pre-built reports.  

**Key challenges addressed by this project:**  
1. Providing **real-time answers** to natural language questions about stock and demand.  
2. Allowing **non-technical users** (store managers, business analysts) to query data without SQL or BI tools.  
3. Using **RAG methodology** to ensure the assistant is both **accurate and grounded in company data**.  

---

## 4. Why RAG for Inventory Intelligence?

RAG (Retrieval-Augmented Generation) combines:  
- **Retrieval**: Fetching relevant knowledge from a vector store.  
- **Generation**: Using LLMs to create natural language answers.  

For this inventory use case:  
- **Traditional LLM**: Might hallucinate or generate irrelevant answers.  
- **RAG-powered LLM**: Ensures every answer is based on **retrieved product data** from the dataset.  

This approach enhances:  
- **Accuracy** – Answers are fact-checked against structured inventory data.  
- **Efficiency** – Faster insights without needing SQL or dashboard navigation.  
- **Explainability** – Assistant can provide not only answers but also **supporting data evidence**.

---

## 5. System Architecture

The architecture consists of several layers:

1. **Data Preprocessing Layer**  
   - Clean the dataset (`CSV`).  
   - Convert product records into **text chunks** (e.g., “Product_40 | Category: Spices | Brand: Aashirvaad | Demand Score: 484”).  
   - Store embeddings in a **vector database** (e.g., FAISS or ChromaDB).  

2. **Retrieval Layer**  
   - When a user asks a question, the system generates an **embedding vector** for the query.  
   - The vector database retrieves the **most relevant product entries**.  

3. **Generation Layer (LLM)**  
   - The retrieved context is passed into the LLM (e.g., GPT, LLaMA, or Groq).  
   - The LLM generates a **natural language response** grounded in the retrieved data.  

4. **User Interface Layer**  
   - Web-based interface built using **Streamlit** or **React**.  
   - Allows managers to chat with the AI Assistant.  
   - Provides **visual outputs** (charts for sales trends, top-demand products).  

---

## 6. Implementation Plan

### Step 1: Data Preparation
- Load the dataset using Pandas.  
- Clean missing values and standardize product names.  
- Convert numerical features into **structured text sentences** for embedding.  

Example sentence:  
*"Product_40 from Aashirvaad in Spices category was restocked 8 times, sold 68 units, and has a demand score of 484."*  

### Step 2: Embedding and Storage
- Use **OpenAI embeddings** or **Sentence Transformers** (e.g., `all-MiniLM-L6-v2`).  
- Store embeddings in **ChromaDB or FAISS**.  

### Step 3: Retrieval
- For each query, compute the embedding.  
- Retrieve **top-k relevant entries**.  

### Step 4: LLM Response Generation
- Use **LangChain framework** for RAG pipeline.  
- Combine retrieved context with user query.  
- Generate structured response with explanations.  

### Step 5: User Interface
- Build a **Streamlit app** for prototyping.  
- Later, upgrade to **React + FastAPI backend** for enterprise deployment.  

---

## 7. Example Queries and Responses

**Query 1:** *“Which brand has the highest demand score overall?”*  
- **Answer:** “Based on the dataset, **Organic India** products show the highest cumulative demand score across all categories.”  

**Query 2:** *“List top 5 products by times restocked.”*  
- **Answer:** “The most frequently restocked products are Product_40, Product_93, Product_21, etc., with 8–10 restocking events each.”  

**Query 3:** *“What is the average demand score for Pulses category?”*  
- **Answer:** “The Pulses category has an average demand score of 430, higher than Spices (400) and lower than Grains (450).”  

**Query 4:** *“How many times was Product_40 restocked in 2024?”*  
- **Answer:** “Product_40 was restocked **8 times** in 2024.”  

---

## 8. Future Enhancements

1. **Forecasting Models**  
   - Integrate time-series forecasting (ARIMA, Prophet, LSTMs) for **predicting future demand**.  

2. **Visualization Dashboards**  
   - Combine RAG assistant with BI-style charts for **trend visualization**.  

3. **Multi-Lingual Support**  
   - Support queries in Hindi, Tamil, and other regional languages.  

4. **Integration with ERP**  
   - Connect assistant with ERP/SAP systems for **real-time inventory updates**.  

5. **Voice Interface**  
   - Enable voice-based queries for store managers on mobile.  

---

## 9. Conclusion

The **RAG-Based Inventory Demand Intelligence Assistant** transforms static datasets into **interactive, intelligent knowledge systems**. Instead of relying on rigid dashboards or complex SQL queries, managers can simply *ask questions* in natural language and get **context-aware, accurate, and explainable answers**.

This approach not only boosts decision-making efficiency but also sets the stage for **next-generation AI-driven supply chain management**.

---

## 10. Word Count

Approx. **1005 words**
