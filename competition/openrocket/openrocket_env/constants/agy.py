"""Set the tool names and extra instruction of the Antigravity CLI benchmark harness (evals/agy/run.sh)."""

# agy gives the model one dispatcher tool for every MCP tool; its ToolName parameter names the real tool.
AGY_MCP_DISPATCHER = "call_mcp_tool"

# The MCP server name in the harness's mcp_config.json.
AGY_SERVER = "openrocket-design"

# A custom agy agent without agy's default prompt sections sees only the dispatcher: no server name and no tool
# schemas, which other harnesses give the model natively. This rule follows the rocket-designer instructions and
# gives the same names and schemas, built from the server's own tool list. {tools} is one line per tool.
AGY_MCP_RULE = (
    'In this harness every OpenRocket tool is on the MCP server "'
    + AGY_SERVER
    + '". Call a tool with '
    + AGY_MCP_DISPATCHER
    + ': ServerName "'
    + AGY_SERVER
    + "\", ToolName the tool's name, and Arguments its arguments. "
    "The tools, with the JSON schema of their arguments:\n{tools}"
)
