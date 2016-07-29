import tokenize
import os
import sys
import astor
import astwalker
from normalisation import get_source_tree

pad_token, pad_id = "§PAD§", 0
oov_token, oov_id = "§OOV§", 1
number_token = "§NUM§"


# Reads and tokensises all python files in the given path
def read_data(path, listfile, word_to_id=None):
    with open(listfile) as f:
        python_files = [os.path.join(path, x) for x in f.read().splitlines()]

    mapping = (lambda x: x) if word_to_id is None else (lambda x: word_to_id.get(x, oov_id))

    data = []
    definition_positions = []
    for filename in python_files:
        try:
            _, tree = get_source_tree(filename)
            with tokenize.open(filename) as f:
                tokens = list(tokenize.generate_tokens(f.readline))

            walker = astwalker.ASTWalker()
            walker.walk(tree)

            data.append([(mapping(preprocess(tokenType, tokenVal)), start) for tokenType, tokenVal, start, _, _
                         in tokens
                         if tokenType != tokenize.COMMENT and
                         not tokenVal.startswith("'''") and
                         not tokenVal.startswith('"""')])
            definition_positions.append(walker.definition_positions)

        except:
            print("Error when tokenizing %s: %s" % (filename, sys.exc_info()[0]))
            raise

    return data, definition_positions


def preprocess(tokentype, tokenval):
    if tokentype == tokenize.NUMBER:
        return number_token

    return tokenval


if __name__ == "__main__":
    path = "/Users/avishkar/pythonRepos"
    listfile = "/Users/avishkar/pythonRepos/debug_files.txt"
    raw_data, definitions = read_data(path, listfile)
    print(raw_data)
    print(definitions)
