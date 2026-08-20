# CLAUDE.md

## 1. Project
HR Analytics AI Application

## 2. Objective
Build an application that analyzes employee data,
identifies attrition patterns, generates recommendations,
and allows users to ask questions about the data.

## 3. Architecture
User
  ↓
Frontend
  ↓
Data Validation
  ↓
Analytics Engine
  ↓
AI/LLM Layer
  ↓
Dashboard + Chatbot

## 4. Frontend
- Streamlit
- Light corporate theme
- Responsive layout
- KPI cards
- Interactive charts
- Filters
- Chat interface

## 5. Backend
- Python
- Pandas for analytics
- Plotly for visualization
- LangGraph for AI workflows
- LLM API integration

## 6. Coding Standards
- Use modular functions
- Use descriptive names
- Add type hints
- Handle exceptions
- Avoid duplicated code
- Never hard-code secrets

## 7. Skills
Use reusable workflows for:
- Data analysis
- Visualization
- Report generation
- Data validation

## 8. Subagents
### Data Analyst
Analyzes datasets and generates KPIs.

### Tester
Validates functionality and edge cases.

### Governance Reviewer
Checks privacy, security, and compliance.

## 9. Hooks
Before important actions:
- Validate input
- Check file type
- Check security rules

After important actions:
- Run tests
- Validate output
- Record errors

## 10. Guardrails
- Never expose API keys
- Never fabricate analysis results
- Do not execute unsafe code
- Validate user-uploaded files
- Do not expose sensitive employee information

## 11. Governance
Follow:
- DPDP Act
- Data minimization
- Purpose limitation
- Role-based access
- Audit logging

## 12. Testing
Run:
- Unit tests
- Integration tests
- UI tests
- Data validation tests
- Security tests

## 13. Test Set
1. Valid CSV upload
2. Valid Excel upload
3. Missing-value dataset
4. Incorrect file format
5. Empty dataset
6. Large dataset
7. Invalid chatbot question
8. Sensitive-data request

## 14. Evaluation
Measure:
- Analysis accuracy
- Answer relevance
- Groundedness
- Hallucination rate
- Test pass rate
- Response time

## 15. Deployment
Local:
1. Install dependencies
2. Configure environment variables
3. Run tests
4. Start Streamlit application

## 16. Definition of Done
Project is complete only when:
- Application runs successfully
- All critical tests pass
- No secrets are exposed
- Governance checks pass
- Documentation is updated

