defmodule SharedTest do
  use ExUnit.Case, async: true

  alias AxonOnnx.Shared

  test "dense_with_bias initializes Gemm parameters without Axon.Shape helpers" do
    model =
      Axon.input("input", shape: {nil, 40})
      |> Shared.dense_with_bias(
        Nx.template({40, 1000}, {:f, 32}),
        Nx.tensor(1.0),
        Nx.tensor(0.5),
        "gemm"
      )

    {init_fn, _predict_fn} = Axon.build(model)

    assert init_fn.(Nx.template({32, 40}, {:f, 32}), %{})
  end
end
