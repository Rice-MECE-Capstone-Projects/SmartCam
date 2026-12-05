#include <iostream>
#include <sdf/sdf.hh>

int main(int argc, char **argv) {
  for (int i = 1; i < argc; ++i) {
    auto tree = std::make_shared<sdf::SDF>();
    if (!sdf::init(tree) || !sdf::readFile(argv[i], tree)) {
      std::cerr << "SDF parse failed " << argv[i] << '\n';
      return 1;
    }
    auto root = tree->Root();
    if (!root || (!root->HasElement("world") && !root->HasElement("model"))) return 2;
  }
  std::cout << argc - 1 << " files parsed with local SDFormat\n";
}
