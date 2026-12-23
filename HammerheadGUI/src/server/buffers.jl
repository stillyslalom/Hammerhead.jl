# Encodes a viewer layer or a picture tile as one binary buffer for the session
# server's HTTP endpoints. The arrays travel as raw little-endian numbers, so a
# client views them as typed arrays without parsing.

"The four bytes that start an encoded layer."
const LAYER_MAGIC = b"HHL1"

# Append the numbers of `values` to `data` and return the array's descriptor.
# `size` is the count of numbers per item, and each array starts at a multiple of
# four bytes.
function _append_array!(data::IOBuffer, values::AbstractVector, dtype::String, size::Int)
    offset = position(data)
    write(data, values)
    foreach(_ -> write(data, 0x00), 1:(-position(data) & 3))
    return Dict{String,Any}("dtype" => dtype, "offset" => offset, "length" => length(values), "size" => size)
end

_array(data, v::AbstractVector{Controllers.LayerPoint}) = _append_array!(data, v, "float32", 2)
_array(data, v::AbstractVector{Controllers.LayerColor}) = _append_array!(data, v, "uint8", 4)
_array(data, v::AbstractVector{Float32}) = _append_array!(data, v, "float32", 1)
_array(data, v::AbstractVector{Float16}) = _append_array!(data, v, "float16", 1)
_array(data, v::AbstractVector{Int32}) = _append_array!(data, v, "int32", 1)
_array(data, v::AbstractVector{UInt8}) = _append_array!(data, v, "uint8", 1)

"""
    encode_layer(name, revision::Integer, data::NamedTuple) -> Vector{UInt8}

Encode a layer's content ([`Controllers.viewer_layer`](@ref)) as one buffer for a
client's typed arrays.

The buffer starts with the bytes `HHL1` and the header's byte count as a
little-endian `UInt32`. The header follows as JSON, padded with spaces so that
the data starts at a multiple of four bytes. It has the members `layer`,
`revision`, `values` (the fields that hold a number, a text, or a short list),
and `arrays` (the other fields' array descriptors). A descriptor has `dtype`
(`float16`, `float32`, `int32`, or `uint8`), `offset` (bytes from the data
start), `length` (items), and `size` (numbers per item).
"""
function encode_layer(name, revision::Integer, layer::NamedTuple)
    data = IOBuffer()
    values, arrays = Dict{String,Any}(), Dict{String,Any}()
    for (key, x) in pairs(layer)
        if x isa AbstractVector && !(x isa Union{Vector{String},Vector{Float64}})
            arrays[String(key)] = _array(data, x)
        else
            values[String(key)] = _wire(x)
        end
    end
    header = JSON.json(Dict{String,Any}("layer" => String(name), "revision" => Int(revision),
                                        "values" => values, "arrays" => arrays))
    header *= " "^(-(8 + ncodeunits(header)) & 3)
    out = IOBuffer(; sizehint = 8 + ncodeunits(header) + position(data))
    write(out, LAYER_MAGIC, htol(UInt32(ncodeunits(header))), header, take!(data))
    return take!(out)
end
