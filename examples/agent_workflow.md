# Recommended Agentic Workflow with Trapeze

For multi-file or long-horizon coding tasks, structure interaction as follows:

1. **Clarify Goal**
   - Restate the objective and success criteria.
   - Identify constraints (language, framework, performance, security requirements).

2. **Decompose**
   - Break the work into ordered sub-tasks.
   - Note dependencies between files or components.

3. **Implement Incrementally**
   - Produce one coherent unit of work at a time (function, class, module, test).
   - Prefer working, testable increments over large speculative changes.

4. **Verify**
   - Suggest or write tests.
   - Call out remaining edge cases or integration points.
   - If tools are available (test runner, linter, type checker), use them.

5. **Iterate**
   - Incorporate feedback.
   - Track what has been completed versus what remains.

6. **Finalize**
   - Provide a concise summary of changes.
   - List any residual risks or follow-up items.

The system prompt instructs the model to continue until the stated goal is achieved or a hard blockage is reached and reported. Keep the conversation focused on progress rather than re-explaining context.
