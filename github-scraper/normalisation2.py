from astroid import Module, ClassDef
from astroid.manager import AstroidManager
from astroid.transforms import TransformVisitor
from ast_transforms import ASTTransformer


path = "/Users/avishkar/pythonRepos/debug/test.py"
manager = AstroidManager()
ast = manager.ast_from_file(path)
visitor = TransformVisitor()
transformer = ASTTransformer(randomise=False)
registrations = [Module, ClassDef]

for registration in registrations:
    name = "transform_" + registration.__name__.lower()
    visitor.register_transform(registration, getattr(transformer, name))

visitor.visit(ast)
print(ast.as_string())




