# Data Sources, Licensing & Preparation Pipeline

## 1. Data Sources

NetSpec-RAG indexes **8 foundational IETF Request for Comments (RFC)** specifications fetched directly from the official IETF RFC Editor archive (`https://www.rfc-editor.org/rfc/rfcXXXX.txt`):

| Protocol    | RFC      | Official Specification Title                            | Source URL                                   |
| :---------- | :------- | :------------------------------------------------------ | :------------------------------------------- |
| **IPv4**    | RFC 791  | Internet Protocol                                       | `https://www.rfc-editor.org/rfc/rfc791.txt`  |
| **DHCP**    | RFC 2131 | Dynamic Host Configuration Protocol                     | `https://www.rfc-editor.org/rfc/rfc2131.txt` |
| **OSPFv2**  | RFC 2328 | OSPF Version 2                                          | `https://www.rfc-editor.org/rfc/rfc2328.txt` |
| **BGP-4**   | RFC 4271 | A Border Gateway Protocol 4 (BGP-4)                     | `https://www.rfc-editor.org/rfc/rfc4271.txt` |
| **IPv6**    | RFC 8200 | Internet Protocol, Version 6 (IPv6) Specification       | `https://www.rfc-editor.org/rfc/rfc8200.txt` |
| **TLS 1.3** | RFC 8446 | The Transport Layer Security (TLS) Protocol Version 1.3 | `https://www.rfc-editor.org/rfc/rfc8446.txt` |
| **QUIC**    | RFC 9000 | QUIC: A UDP-Based Multiplexed and Secure Transport      | `https://www.rfc-editor.org/rfc/rfc9000.txt` |
| **TCP**     | RFC 9293 | Transmission Control Protocol (TCP)                     | `https://www.rfc-editor.org/rfc/rfc9293.txt` |

In addition, the `eval/` directory contains a **45-question curated benchmark dataset** constructed manually from these 8 specifications (plus out-of-scope negative test cases covering MPLS, IS-IS, HTTP/3, STP, and EIGRP).

---

## 2. Licensing & Terms of Use

- **IETF RFC Corpus:** All indexed RFC documents are published by the **Internet Engineering Task Force (IETF)** and governed by the **IETF Trust Legal Provisions (TLP)** (_Trust Legal Provisions Relating to IETF Documents_, [trustee.ietf.org](https://trustee.ietf.org/license-info/)). Under TLP Section 3, RFC texts may be freely copied, published, displayed, and distributed in whole or in part for educational and engineering applications, provided proper attribution to the IETF and original RFC numbers/sections is maintained.
- **Project Source Code & Evaluation Dataset:** All custom Python source code (`src/`, `tests/`, `eval/`) and documentation in this repository are released under the **MIT License** for academic and non-commercial reuse.

---

## 3. Data Preparation & Indexing Steps

The ingestion pipeline (`src/ingestion/`) transforms raw ASCII RFC texts into a hybrid-searchable knowledge base through four deterministic stages:

1. **Automated Retrieval & Caching:**
   - Downloads raw plain-text RFC files from `rfc-editor.org` into local staging storage.
2. **Boilerplate & Pagination Sanitization:**
   - Strips ASCII form-feed characters (`\f`), repeated page headers/footers (`RFC XXXX ... [Page N]`), and front-matter status boilerplate so that multi-page state machine descriptions, ASCII packet bit-diagrams, and option tables remain contiguous.
3. **Section-Aware Hierarchical Chunking:**
   - Parses numbered section and appendix headers (e.g., `Section 8.2.2`, `Appendix A.3.1`) via regex boundary detection before applying bounded recursive splitting.
   - Produces **~1,235 chunks**, each tagged with structured metadata:
     - `protocol` (`IPv4`, `DHCP`, `OSPF`, `BGP`, `IPv6`, `TLS`, `QUIC`, `TCP`)
     - `rfc_number` (e.g., `"2328"`)
     - `section` (e.g., `"Section A.3.1"`)
4. **Dual Hybrid Indexing:**
   - **Dense Vector Store (ChromaDB):** Generates dense semantic embeddings using Sentence-Transformers and persists them to local SQLite/HNSW storage (`chroma.sqlite3`).
   - **Sparse Lexical Index (BM25):** Tokenizes exact protocol terms, hex constants, header field names, and numeric identifiers for lexical rank fusion at query time.
