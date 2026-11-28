{
  description = "Example Python flake";

  inputs = {
    nixpkgs.url = "nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }: let
    system = "x86_64-linux";
    pkgs = import nixpkgs { inherit system; };
  in {
    devShell.${system} = pkgs.mkShell {
      buildInputs = [
        (pkgs.python314.withPackages (python-pkgs: [
          # User libraries
          python-pkgs.sympy
          python-pkgs.mpmath
          python-pkgs.ruff
        ]))

        pkgs.pyright
      ];
    };
  };
}
