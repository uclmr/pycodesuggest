import re
import ast
import pickle

import astor
import os
import astwalker


def test():
    source_path = "/Users/avishkar/pythonRepos/"
    target_path = "/Users/avishkar/pythonRepos_normalised/"
    ast_target_path = "/Users/avishkar/pythonRepos_ast_normalised/"

    train_file = os.path.join(source_path, "train_files.txt")

    with open(train_file) as f:
        python_files = f.read().splitlines()

    for filename in python_files[8:9]:
        try:
            input_file = os.path.join(source_path, filename)
            target_file = os.path.join(target_path, filename)
            ast_target_file = os.path.join(ast_target_path, filename)

            print(filename)
            source, tree = get_source_tree(input_file)

            walker = astwalker.ASTWalker()
            walker.walk(tree)
            walker.process_replace_queue()
            walker.print()

            print(walker.names)

            new_source = replace_source(source, walker.names)
            ast_source = astor.to_source(tree)

            writefile(target_file, new_source)
            writefile(ast_target_file, ast_source)
            writefile(target_file + ".tree", astor.dump_tree(tree))

            writemapping(walker.names, target_file + ".map")
            writemapping(walker.names, ast_target_file + ".map")
        except:
            raise


def writemapping(mapping, map_file):
    with open(map_file, 'wb') as f:
        pickle.dump(mapping, f)


def writefile(target, source):
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, 'w') as f:
        f.write(source)


def replace_source(source, name_dict):
    replace_order = ["Class", "function", "attribute", "arg", "var"]
    for scope in name_dict:
        for typename in set(replace_order).intersection(name_dict[scope].keys()):
            for name in name_dict[scope][typename]:
                source = re.sub(r"\b" + name + r"\b", name_dict[scope][typename][name], source)

    return source


def get_source_tree(filename):
    with open(filename, 'r') as f:
        fstr = f.read()
    fstr = fstr.replace('\r\n', '\n').replace('\r', '\n')
    if not fstr.endswith('\n'):
        fstr += '\n'
    return fstr, ast.parse(fstr, filename=filename)

if __name__ == "__main__":
    test()



