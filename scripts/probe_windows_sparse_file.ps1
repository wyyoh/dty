[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string] $BackingPath,

    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z]:\\$')]
    [string] $DriveRoot
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Text;

public static class SacfStorageNative
{
    public const uint FILE_READ_ATTRIBUTES = 0x00000080;
    public const uint FILE_SHARE_READ = 0x00000001;
    public const uint FILE_SHARE_WRITE = 0x00000002;
    public const uint OPEN_EXISTING = 3;

    [StructLayout(LayoutKind.Sequential)]
    public struct BY_HANDLE_FILE_INFORMATION
    {
        public uint FileAttributes;
        public System.Runtime.InteropServices.ComTypes.FILETIME CreationTime;
        public System.Runtime.InteropServices.ComTypes.FILETIME LastAccessTime;
        public System.Runtime.InteropServices.ComTypes.FILETIME LastWriteTime;
        public uint VolumeSerialNumber;
        public uint FileSizeHigh;
        public uint FileSizeLow;
        public uint NumberOfLinks;
        public uint FileIndexHigh;
        public uint FileIndexLow;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct FILE_BASIC_INFO
    {
        public long CreationTime;
        public long LastAccessTime;
        public long LastWriteTime;
        public long ChangeTime;
        public uint FileAttributes;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct FILE_STANDARD_INFO
    {
        public long AllocationSize;
        public long EndOfFile;
        public uint NumberOfLinks;
        public byte DeletePending;
        public byte Directory;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern IntPtr CreateFileW(
        string fileName,
        uint desiredAccess,
        uint shareMode,
        IntPtr securityAttributes,
        uint creationDisposition,
        uint flagsAndAttributes,
        IntPtr templateFile
    );

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool GetFileInformationByHandle(
        IntPtr file,
        out BY_HANDLE_FILE_INFORMATION information
    );

    [DllImport("kernel32.dll", EntryPoint = "GetFileInformationByHandleEx", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool GetFileBasicInformation(
        IntPtr file,
        int informationClass,
        out FILE_BASIC_INFO information,
        uint bufferSize
    );

    [DllImport("kernel32.dll", EntryPoint = "GetFileInformationByHandleEx", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool GetFileStandardInformation(
        IntPtr file,
        int informationClass,
        out FILE_STANDARD_INFO information,
        uint bufferSize
    );

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern uint GetFinalPathNameByHandleW(
        IntPtr file,
        StringBuilder filePath,
        uint filePathSize,
        uint flags
    );

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool CloseHandle(IntPtr handle);

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool GetDiskFreeSpaceExW(
        string directoryName,
        out ulong freeBytesAvailable,
        out ulong totalBytes,
        out ulong totalFreeBytes
    );

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool GetDiskFreeSpaceW(
        string rootPathName,
        out uint sectorsPerCluster,
        out uint bytesPerSector,
        out uint numberOfFreeClusters,
        out uint totalNumberOfClusters
    );

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool GetVolumeInformationW(
        string rootPathName,
        StringBuilder volumeNameBuffer,
        uint volumeNameSize,
        out uint volumeSerialNumber,
        out uint maximumComponentLength,
        out uint fileSystemFlags,
        StringBuilder fileSystemNameBuffer,
        uint fileSystemNameSize
    );
}
'@

function Throw-Win32Error([string] $Operation) {
    $code = [Runtime.InteropServices.Marshal]::GetLastWin32Error()
    $exception = [ComponentModel.Win32Exception]::new($code)
    throw "$Operation failed (Win32 $code): $($exception.Message)"
}

function Get-HandleSnapshot([IntPtr] $Handle) {
    $legacy = [SacfStorageNative+BY_HANDLE_FILE_INFORMATION]::new()
    if (-not [SacfStorageNative]::GetFileInformationByHandle($Handle, [ref] $legacy)) {
        Throw-Win32Error 'GetFileInformationByHandle'
    }
    $basic = [SacfStorageNative+FILE_BASIC_INFO]::new()
    $basicSize = [uint32] [Runtime.InteropServices.Marshal]::SizeOf(
        [type] [SacfStorageNative+FILE_BASIC_INFO]
    )
    if (-not [SacfStorageNative]::GetFileBasicInformation(
        $Handle, 0, [ref] $basic, $basicSize
    )) {
        Throw-Win32Error 'GetFileInformationByHandleEx(FileBasicInfo)'
    }
    $standard = [SacfStorageNative+FILE_STANDARD_INFO]::new()
    $standardSize = [uint32] [Runtime.InteropServices.Marshal]::SizeOf(
        [type] [SacfStorageNative+FILE_STANDARD_INFO]
    )
    if (-not [SacfStorageNative]::GetFileStandardInformation(
        $Handle, 1, [ref] $standard, $standardSize
    )) {
        Throw-Win32Error 'GetFileInformationByHandleEx(FileStandardInfo)'
    }
    $pathBuffer = [Text.StringBuilder]::new(32768)
    $pathLength = [SacfStorageNative]::GetFinalPathNameByHandleW(
        $Handle, $pathBuffer, [uint32] $pathBuffer.Capacity, 0
    )
    if ($pathLength -eq 0 -or $pathLength -ge [uint32] $pathBuffer.Capacity) {
        Throw-Win32Error 'GetFinalPathNameByHandleW'
    }
    $finalPath = $pathBuffer.ToString()
    if ($finalPath.StartsWith('\\?\UNC\', [StringComparison]::OrdinalIgnoreCase)) {
        $finalPath = '\\' + $finalPath.Substring(8)
    }
    elseif ($finalPath.StartsWith('\\?\', [StringComparison]::OrdinalIgnoreCase)) {
        $finalPath = $finalPath.Substring(4)
    }
    $legacyEndOfFile = ([uint64] $legacy.FileSizeHigh * [uint64] 4294967296) +
        [uint64] $legacy.FileSizeLow
    if (
        $standard.Directory -ne 0 -or
        $standard.DeletePending -ne 0 -or
        $standard.EndOfFile -lt 0 -or
        $standard.AllocationSize -lt 0 -or
        [uint64] $standard.EndOfFile -ne $legacyEndOfFile -or
        $basic.FileAttributes -ne $legacy.FileAttributes -or
        $standard.NumberOfLinks -ne $legacy.NumberOfLinks
    ) {
        throw 'Handle information classes are internally inconsistent'
    }
    return [ordered] @{
        final_path = $finalPath
        volume_serial = [uint32] $legacy.VolumeSerialNumber
        file_index = ([uint64] $legacy.FileIndexHigh * [uint64] 4294967296) +
            [uint64] $legacy.FileIndexLow
        attributes = [uint32] $basic.FileAttributes
        creation_time = [int64] $basic.CreationTime
        last_write_time = [int64] $basic.LastWriteTime
        logical_bytes = [uint64] $standard.EndOfFile
        allocated_bytes = [uint64] $standard.AllocationSize
        number_of_links = [uint32] $standard.NumberOfLinks
    }
}

function Assert-SameHandleSnapshot($Before, $After) {
    foreach ($name in @(
        'final_path', 'volume_serial', 'file_index', 'attributes',
        'creation_time', 'last_write_time', 'logical_bytes', 'allocated_bytes',
        'number_of_links'
    )) {
        if ($Before[$name] -ne $After[$name]) {
            throw "Backing file changed while the evidence handle was held: $name"
        }
    }
}

$requestedPath = [IO.Path]::GetFullPath($BackingPath)
$invalidHandle = [IntPtr]::new(-1)
$handle = [SacfStorageNative]::CreateFileW(
    $requestedPath,
    [SacfStorageNative]::FILE_READ_ATTRIBUTES,
    [SacfStorageNative]::FILE_SHARE_READ -bor [SacfStorageNative]::FILE_SHARE_WRITE,
    [IntPtr]::Zero,
    [SacfStorageNative]::OPEN_EXISTING,
    0,
    [IntPtr]::Zero
)
if ($handle -eq $invalidHandle) {
    Throw-Win32Error 'CreateFileW'
}
try {
    $information = Get-HandleSnapshot $handle
    if (-not [string]::Equals(
        $information.final_path,
        $requestedPath,
        [StringComparison]::OrdinalIgnoreCase
    )) {
        throw 'Handle final path differs from the exact requested path (reparse path rejected)'
    }
    $handleRoot = [IO.Path]::GetPathRoot([string] $information.final_path)
    if (-not [string]::Equals(
        $handleRoot,
        $DriveRoot,
        [StringComparison]::OrdinalIgnoreCase
    )) {
        throw 'Handle final path is not on the expected drive root'
    }

    $freeAvailable = [uint64] 0
    $totalBytes = [uint64] 0
    $totalFreeBytes = [uint64] 0
    if (-not [SacfStorageNative]::GetDiskFreeSpaceExW(
        $DriveRoot,
        [ref] $freeAvailable,
        [ref] $totalBytes,
        [ref] $totalFreeBytes
    )) {
        Throw-Win32Error 'GetDiskFreeSpaceExW'
    }

    $sectorsPerCluster = [uint32] 0
    $bytesPerSector = [uint32] 0
    $freeClusters = [uint32] 0
    $totalClusters = [uint32] 0
    if (-not [SacfStorageNative]::GetDiskFreeSpaceW(
        $DriveRoot,
        [ref] $sectorsPerCluster,
        [ref] $bytesPerSector,
        [ref] $freeClusters,
        [ref] $totalClusters
    )) {
        Throw-Win32Error 'GetDiskFreeSpaceW'
    }
    $clusterBytes = [uint64] $sectorsPerCluster * [uint64] $bytesPerSector

    $volumeName = [Text.StringBuilder]::new(261)
    $fileSystemName = [Text.StringBuilder]::new(261)
    $volumeSerial = [uint32] 0
    $maximumComponentLength = [uint32] 0
    $fileSystemFlags = [uint32] 0
    if (-not [SacfStorageNative]::GetVolumeInformationW(
        $DriveRoot,
        $volumeName,
        [uint32] $volumeName.Capacity,
        [ref] $volumeSerial,
        [ref] $maximumComponentLength,
        [ref] $fileSystemFlags,
        $fileSystemName,
        [uint32] $fileSystemName.Capacity
    )) {
        Throw-Win32Error 'GetVolumeInformationW'
    }
    if ($information.volume_serial -ne $volumeSerial) {
        throw 'File-handle and volume-root serial numbers differ'
    }
    $finalInformation = Get-HandleSnapshot $handle
    Assert-SameHandleSnapshot $information $finalInformation
}
finally {
    if (-not [SacfStorageNative]::CloseHandle($handle)) {
        Throw-Win32Error 'CloseHandle'
    }
}

$attributes = [uint32] $information.attributes
$sparseFlag = [uint32] [IO.FileAttributes]::SparseFile
$reparseFlag = [uint32] [IO.FileAttributes]::ReparsePoint
$invariant = [Globalization.CultureInfo]::InvariantCulture
$payload = [ordered] @{
    schema_version = 1
    recorded_utc = [DateTime]::UtcNow.ToString('o', $invariant)
    powershell_version = $PSVersionTable.PSVersion.ToString()
    powershell_edition = [string] $PSVersionTable.PSEdition
    backing = [ordered] @{
        requested_path = $BackingPath
        final_path = [string] $information.final_path
        volume_root = $DriveRoot
        volume_serial_hex = $volumeSerial.ToString('x8', $invariant)
        file_id_hex = ([uint64] $information.file_index).ToString('x16', $invariant)
        attributes_uint32 = [uint64] $attributes
        sparse = [bool] (($attributes -band $sparseFlag) -ne 0)
        reparse_point = [bool] (($attributes -band $reparseFlag) -ne 0)
        logical_bytes = [uint64] $information.logical_bytes
        allocated_bytes = [uint64] $information.allocated_bytes
        creation_time_utc = [DateTime]::FromFileTimeUtc(
            [int64] $information.creation_time
        ).ToString('o', $invariant)
        last_write_time_utc = [DateTime]::FromFileTimeUtc(
            [int64] $information.last_write_time
        ).ToString('o', $invariant)
    }
    drive = [ordered] @{
        root = $DriveRoot
        filesystem = $fileSystemName.ToString()
        cluster_bytes = [uint64] $clusterBytes
        total_bytes = [uint64] $totalBytes
        available_free_bytes = [uint64] $freeAvailable
    }
}

[Console]::Out.WriteLine(($payload | ConvertTo-Json -Depth 5 -Compress))
