#requires -Version 7.0
# Fails if this repository holds something that must not be published: private paths, keys, recordings,
# databases, or names of real people. Looks at the tracked files and their names, the messages and
# contents of every commit that isn't on GitHub yet, tags, and the metadata of pictures.
#   ./check-public.ps1                 with the names in ~/.public-check-names
#   ./check-public.ps1 -Words <file>   also other words, one regular expression a line
# Keep both lists out of every repository. Matches are reported by place, never printed.
param([string[]]$Words = @($env:PUBLIC_CHECK_WORDS), [string]$Names = (Join-Path $HOME '.public-check-names'), [switch]$NamesRequired)
$ErrorActionPreference = 'Stop'
$patterns = @(
    '[a-z]:[\\/]+Users[\\/]+(?!you\b|me\b|name\b|<)[\w.-]+'
    '\bDESKTOP-[A-Z0-9]{7}\b'
    '(?-i:(?:sk-|ghp_|github_pat_|hf_)[A-Za-z0-9_-]{24,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)'
)
$lists = @($Words | Where-Object { $_ })
if (Test-Path -LiteralPath $Names) { $lists += $Names } elseif ($NamesRequired) { throw "The list of names is missing: $Names" }
foreach ($list in $lists) {
    $own = @(Get-Content -LiteralPath $list | Where-Object { $_.Trim() -and !$_.StartsWith('#') })
    if (!$own.Count) { throw "$list holds no words." }
    $patterns += $own
}
$any = [regex]::new(($patterns | ForEach-Object { "(?:$_)" }) -join '|', 'IgnoreCase, CultureInvariant')
$kinds = '\.(wav|mp3|m4a|flac|ogg|mp4|mkv|webm|onnx|bin|gguf|sqlite\w*|db|pfx|pem|key|env|pdf|docx|zip|7z)$|\.verbatim\.json$'
$latin = [Text.Encoding]::Latin1
$found = [Collections.Generic.SortedSet[string]]::new()

function Expand-Zlib([byte[]]$Bytes) {
    $in = [IO.Compression.ZLibStream]::new([IO.MemoryStream]::new($Bytes), [IO.Compression.CompressionMode]::Decompress)
    $to = [IO.MemoryStream]::new()
    try { $in.CopyTo($to) } catch { } finally { $in.Dispose() }
    $to.ToArray()
}
# What a picture says besides its pixels. The pixels themselves would match short names by chance.
function Get-Metadata([byte[]]$b) {
    $out = [IO.MemoryStream]::new()
    $keep = { param([int]$At, [int]$Count) if ($Count -gt 0) { $out.Write($b, $At, [Math]::Min($Count, $b.Length - $At)); $out.WriteByte(10) } }
    $be = { param([int]$At, [int]$Size) $n = 0L; for ($k = 0; $k -lt $Size; $k++) { $n = $n * 256 + $b[$At + $k] }; $n }
    if ($b.Length -gt 8 -and $latin.GetString($b, 1, 3) -ceq 'PNG') {
        for ($i = 8; $i + 12 -le $b.Length;) {
            $size = & $be $i 4
            $kind = $latin.GetString($b, $i + 4, 4)
            if ($i + 12 + $size -gt $b.Length) { break }
            if ($kind -cne 'IDAT') { & $keep ($i + 8) $size }
            if ($kind -cin 'zTXt', 'iTXt', 'iCCP' -and $size) {
                # The compressed text starts at the first place that unpacks.
                $body = [byte[]]$b[($i + 8)..($i + 7 + $size)]
                for ($k = 0; $k -lt [Math]::Min($body.Length - 2, 400); $k++) {
                    if ($body[$k] -ne 0x78) { continue }
                    $text = [byte[]](Expand-Zlib ([byte[]]$body[$k..($body.Length - 1)]))
                    if ($text.Length) { $out.Write($text, 0, $text.Length); break }
                }
            }
            $i += 12 + $size
            if ($kind -ceq 'IEND') { break }
        }
        & $keep $i ($b.Length - $i)
        return , $out.ToArray()
    }
    if ($b.Length -gt 4 -and $b[0] -eq 0xFF -and $b[1] -eq 0xD8) {
        for ($i = 2; $i + 4 -le $b.Length -and $b[$i] -eq 0xFF -and $b[$i + 1] -ne 0xDA;) {
            $size = & $be ($i + 2) 2
            & $keep ($i + 4) ($size - 2)
            $i += 2 + $size
        }
        return , $out.ToArray()
    }
    , $b
}
function Test-Content([string]$Place, [byte[]]$Bytes) {
    if ([Array]::IndexOf($Bytes, [byte]0) -lt 0) {
        $n = 0
        foreach ($line in [Text.Encoding]::UTF8.GetString($Bytes) -split "`n") { $n++; if ($any.IsMatch($line)) { [void]$found.Add("${Place}:$n") } }
        return
    }
    $picture = $Bytes.Length -gt 4 -and (($latin.GetString($Bytes, 1, 3) -ceq 'PNG') -or ($Bytes[0] -eq 0xFF -and $Bytes[1] -eq 0xD8))
    $data = [byte[]](Get-Metadata $Bytes)
    # Other files can hold anything, so only longer runs of text in them count as words.
    $least = $picture ? 3 : 8
    $wide = $latin.GetString($data) -replace "([\x20-\x7e])\x00", '$1'
    foreach ($text in $latin.GetString($data), $wide) {
        foreach ($run in [regex]::Matches($text, "[\x20-\x7e\xa0-\xff]{$least,}")) { if ($any.IsMatch($run.Value)) { [void]$found.Add("${Place}: inside, such as its metadata"); return } }
    }
}
function Test-Name([string]$Place, [string]$File) {
    if ($File -match $kinds) { [void]$found.Add("${Place}: this kind of file") }
    if ($any.IsMatch($File)) { [void]$found.Add("${Place}: its name") }
}
function Read-Blob([string]$Id) {
    $start = [Diagnostics.ProcessStartInfo]::new('git', "-C `"$root`" cat-file blob $Id")
    $start.RedirectStandardOutput = $true
    $p = [Diagnostics.Process]::Start($start)
    $to = [IO.MemoryStream]::new()
    $p.StandardOutput.BaseStream.CopyTo($to)
    $p.WaitForExit()
    if ($p.ExitCode) { throw "Git could not read $Id." }
    , $to.ToArray()
}

$root = git -C $PSScriptRoot rev-parse --show-toplevel
$staged = @(git -C $root -c core.quotePath=false ls-files -s)
if ($LASTEXITCODE -or !$staged.Count) { throw 'No tracked files found.' }
$seen = @{}
foreach ($entry in $staged) {
    $info, $file = $entry -split "`t", 2
    $seen[($info -split ' ')[1]] = $true
    Test-Name $file $file
    Test-Content $file ([IO.File]::ReadAllBytes((Join-Path $root $file)))
}
# A file that a later commit removed is still published with the earlier one.
$commits = @()
git -C $root rev-parse -q --verify HEAD | Out-Null
if (!$LASTEXITCODE) {
    git -C $root rev-parse -q --verify origin/HEAD | Out-Null
    $new = $LASTEXITCODE ? @('HEAD') : @('HEAD', '^origin/HEAD')
    $commits = @(git -C $root rev-list $new)
    foreach ($id in $commits) {
        $about = git -C $root log -1 --format='%B%n%an%n%cn%n%D' $id | Out-String
        if ($any.IsMatch($about)) { [void]$found.Add("commit $($id.Substring(0, 8)): its message or author") }
    }
    foreach ($entry in git -C $root -c core.quotePath=false rev-list --objects $new) {
        $id, $file = $entry -split ' ', 2
        if (!$file -or $seen[$id] -or (git -C $root cat-file -t $id) -ne 'blob') { continue }
        $seen[$id] = $true
        Test-Name "an earlier $file" $file
        Test-Content "an earlier $file" (Read-Blob $id)
    }
}
foreach ($tag in git -C $root for-each-ref --format='%(refname:short)' refs/tags) {
    if ($any.IsMatch("$tag`n" + (git -C $root tag -l --format='%(contents)' $tag | Out-String))) { [void]$found.Add('a tag: its name or message') }
}
if ($found.Count) { throw "Not for a public repository:`n" + ($found -join "`n") }
"Checked $($staged.Count) files and $($commits.Count) new commits$(if ($lists.Count) { ' with your own words' })."
