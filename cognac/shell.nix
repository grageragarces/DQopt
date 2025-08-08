{ pkgs ? import (fetchTarball "https://github.com/NixOS/nixpkgs/archive/refs/tags/23.11.tar.gz") {} }:

pkgs.mkShell rec {
  buildInputs = with pkgs; [
    git
    vim
    zlib
    stdenv.cc.cc.lib
    (python310.withPackages(pypkgs: with pypkgs; [ tox ]))
    python311
    python312
    jetbrains.pycharm-community
  ];

  LD_LIBRARY_PATH="$LD_LIBRARY_PATH:${pkgs.lib.makeLibraryPath buildInputs}";
}

