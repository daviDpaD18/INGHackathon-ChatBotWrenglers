# GTM-CHAT Registration Feature Guide

## Overview

The colleague registration page allows employees to register their expertise so they can be recommended to others when they ask related questions.

## How Registration Works

### For Users (Registering as Experts)

1. **Start Chatting:** Open GTM-CHAT and click the **"Register as Expert"** button in the welcome message
   
2. **Fill Out Registration Form:**
   - **Full Name** (required): Your name
   - **Your Role** (required): Your position (e.g., "Database Engineer", "System Administrator")
   - **Key Skills** (required): Comma-separated list of your expertise areas
     - Examples: `PostgreSQL, replication, backup, UNIX, MySQL`
   - **Recent Projects** (optional): Projects you've worked on
     - Examples: `PostgreSQL replication setup, Database tuning, UNIX migration`
   - **Bio/Background** (optional): Your experience background
   - **Contact Email** (required): Your email address

3. **Confirmation:** Once submitted, you'll see a success message and be added to the colleague network

### Data Storage

- **Location:** `employees.json` (human-editable JSON file)
- **Format:** Standard Employee schema with name, role, skills, projects, bio, contact, timestamp
- **Persistence:** All data is saved in JSON format (no database required)

### Example Registration

```json
{
  "id": 6,
  "name": "John Smith",
  "role": "Database Engineer",
  "skills": ["PostgreSQL", "replication", "backup", "monitoring"],
  "projects": ["PostgreSQL replication setup", "Database tuning"],
  "bio": "8+ years in production database administration",
  "contact": "john.smith@example.com",
  "added_at": "2026-02-09T15:30:00.000000"
}
```

## For Chat Users (Getting Recommendations)

When you ask a question in GTM-CHAT:

1. **Query Processing:** Your question is analyzed for relevant skills/keywords
2. **Expert Matching:** The system matches your query against registered colleagues' expertise
3. **Recommendations:** Top 3 colleagues with relevant skills are suggested in the response
4. **Contact Info:** Each recommendation includes their role, email, and matched skills

### Example Response with Colleagues

```
📚 Answer
PostgreSQL replication is set up by configuring the primary and replica servers...

📖 Sources
🟢 PostgreSQL Documentation (Chunk pg__42)
...

👥 Recommended Colleagues
**John Smith** — Database Engineer
📧 john.smith@example.com
✨ Relevance: 92%
🎯 Relevant Skills: PostgreSQL, replication, monitoring
```

## Viewing Registered Colleagues

1. In the chat, click **"View Colleagues"** button
2. See a list of all registered colleagues with:
   - Name and role
   - Email contact
   - Skills and projects

## Managing Registrations (Admin)

### Edit a Colleague

Edit `employees.json` directly:
```bash
# Open in VS Code or your editor
code employees.json
```

### Delete a Colleague

Remove the entry from `employees.json` and save.

### Bulk Operations

All employee data is in standard JSON format, making it easy to:
- Import from CSV (convert to JSON)
- Export for reporting
- Synchronize with HR systems
- Backup and restore

## Technical Details

### Matching Algorithm

The colleague recommendation system uses **TF-IDF (Term Frequency-Inverse Document Frequency)** to match queries with employee expertise:

1. **Vectorization:** Employee skills/projects/bio converted to numeric vectors
2. **Similarity Scoring:** Query matched against employee vectors using cosine similarity
3. **Ranking:** Top 3 colleagues ranked by relevance score
4. **Filtering:** Only colleagues with relevance > 30% are recommended

### Integration with RAG Pipeline

```
User Query
    ↓
[Embedding] → Retrieve documents + Recommend colleagues
    ↓
[Processing]
├─ Document retrieval (FAISS + BM25)
└─ Colleague matching (TF-IDF)
    ↓
[Response Generation]
├─ Answer from LLM
├─ Source citations
└─ Expert recommendations
```

## Configuration

### Adjusting Colleague Recommendations

Edit `rag.py` to change colleague matching behavior:

```python
# In RAGPipeline.__init__()
colleague_top_k = 3  # Number of colleagues to recommend (default: 3)
```

## Troubleshooting

### Registration Form Not Appearing

- Ensure you're on the chat page
- Click the "Register as Expert" button in the welcome message
- Check browser console for errors (press F12)

### Registered Colleague Not Being Recommended

- Check that their skills match your query keywords
- Skills are matched using TF-IDF, so exact keywords help
- Example: If registering "PostgreSQL", queries must mention "PostgreSQL" or similar terms

### Email Validation Failing

- Ensure email contains '@' symbol
- Format: `name@domain.com`

---

**Last Updated:** 2026-02-09
**Feature Status:** Ready for production use
