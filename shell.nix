{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  buildInputs = with pkgs; [
    (python3.withPackages (ps: with ps; [
      flask
      pandas
      scikitlearn
      joblib
      matplotlib
    ]))
  ];
}
