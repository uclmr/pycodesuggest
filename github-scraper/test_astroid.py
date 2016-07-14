from astroid.manager import AstroidManager

path = "/Users/avishkar/pythonRepos/debug/test.py"
manager = AstroidManager()
ast = manager.ast_from_file(path)

print(ast.as_string())


